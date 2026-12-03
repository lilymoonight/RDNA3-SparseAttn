"""
CPU-only portability and fallback parity tests for `rdna3_sparse_attn`.

Runs with zero GPU requirements to verify imports, reference fallbacks, edge cases,
and decoupled adapter logic on any machine (Linux/Windows/macOS CPU).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

import rdna3_sparse_attn as rsa
from rdna3_sparse_attn.adapters.flashvsr import clone_kv_window
from rdna3_sparse_attn.adapters.seedvr2 import _detach_oversized_memory_view, patch_seedvr2_dit, patch_seedvr2_vae


def _manual_block_sparse_ref(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    num_heads: int,
    block_mask: torch.Tensor | None,
) -> torch.Tensor:
    B, Sq, HD = q_bshd.shape
    Sk = k_bshd.shape[1]
    D = HD // num_heads
    q = q_bshd.view(B, Sq, num_heads, D).transpose(1, 2).float()
    k = k_bshd.view(B, Sk, num_heads, D).transpose(1, 2).float()
    v = v_bshd.view(B, Sk, num_heads, D).transpose(1, 2).float()
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if block_mask is not None:
        m = block_mask.bool().repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)[..., :Sq, :Sk]
        any_valid = m.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~m, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(any_valid, probs, torch.zeros_like(probs))
    else:
        probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).transpose(1, 2).reshape(B, Sq, HD)
    return out.to(q_bshd.dtype)


def test_sparse_and_dense_attn_cpu() -> None:
    torch.manual_seed(42)
    B, H, Sq, Sk, D = 1, 4, 150, 270, 128
    q = torch.randn(B, Sq, H * D, dtype=torch.bfloat16)
    k = torch.randn(B, Sk, H * D, dtype=torch.bfloat16)
    v = torch.randn(B, Sk, H * D, dtype=torch.bfloat16)

    Bq = (Sq + 127) // 128
    Bk = (Sk + 127) // 128
    mask = torch.zeros((B, H, Bq, Bk), dtype=torch.bool)
    mask[:, :, 0, 0] = True
    mask[:, :, 0, 2] = True
    mask[:, :, 1, 1] = True
    # Leave head 3, qb 1 completely masked to verify zero-output (no NaN)
    mask[0, 3, 1, :] = False

    out_sparse = rsa.block_sparse_attn_bf16(q, k, v, num_heads=H, block_mask=mask, layout="bshd")
    ref_sparse = _manual_block_sparse_ref(q, k, v, H, mask)
    assert not torch.isnan(out_sparse).any(), "NaN detected on masked attention row"
    cos = F.cosine_similarity(out_sparse.float().flatten(), ref_sparse.float().flatten(), dim=0).item()
    assert cos > 0.9998, f"CPU block_sparse_attn parity failed: cos={cos}"

    # Verify BHSD wrapper (`block_sparse_attn_func`)
    q_bhsd = q.view(B, Sq, H, D).transpose(1, 2).contiguous()
    k_bhsd = k.view(B, Sk, H, D).transpose(1, 2).contiguous()
    v_bhsd = v.view(B, Sk, H, D).transpose(1, 2).contiguous()
    out_bhsd = rsa.block_sparse_attn_func(q_bhsd, k_bhsd, v_bhsd, block_mask=mask)
    assert out_bhsd.shape == (B, H, Sq, D)
    assert torch.allclose(out_bhsd.float(), out_sparse.view(B, Sq, H, D).transpose(1, 2).float(), atol=1e-2, rtol=1e-2)

    # Verify upstream CUDA 3D packed varlen signature & sys.modules shim
    rsa.install_block_sparse_attn_shim(force=True)
    from block_sparse_attn import block_sparse_attn_func as shimmed_bsa  # type: ignore[import-not-found]

    cu_q = torch.tensor([0, Sq], dtype=torch.int32)
    cu_k = torch.tensor([0, Sk], dtype=torch.int32)
    hmt = torch.ones(H, dtype=torch.int32)
    out_varlen = shimmed_bsa(
        q.view(Sq, H, D),
        k.view(Sk, H, D),
        v.view(Sk, H, D),
        cu_q,
        cu_k,
        hmt,
        None,
        mask,
        Sq,
        Sk,
        0.0,
        deterministic=False,
        softmax_scale=None,
        is_causal=False,
    )
    assert out_varlen.shape == (Sq, H, D)
    assert torch.allclose(out_varlen.float(), out_sparse.view(Sq, H, D).float(), atol=1e-2, rtol=1e-2)

    # Verify dense Cross-Attention
    out_dense = rsa.dense_flash_attn_bf16(q, k, v, num_heads=H)
    ref_dense = _manual_block_sparse_ref(q, k, v, H, None)
    cos_d = F.cosine_similarity(out_dense.float().flatten(), ref_dense.float().flatten(), dim=0).item()
    assert cos_d > 0.9998, f"CPU dense_flash_attn parity failed: cos={cos_d}"


def test_radix_topk_cpu() -> None:
    torch.manual_seed(7)
    flat = torch.randn(6, 512, dtype=torch.float32)
    flat[0, :10] = 0.0  # tie stress
    for k_idx in (0, 1, 64, 255, 511):
        mask = rsa.exact_radix_topk_gt_mask(flat, k_idx)
        if k_idx == 0:
            ref = torch.zeros_like(mask)
        else:
            thresh = torch.topk(flat, k=k_idx + 1, dim=1, largest=True).values[:, -1:]
            ref = flat > thresh
        assert torch.equal(mask, ref), f"CPU radix topk mismatch for k_idx={k_idx}"


def test_wmma_conv_cpu() -> None:
    torch.manual_seed(11)
    # 2D LDS64 packed path with past_nhwc + skip_nhwc + ReLU
    x = torch.randn(2, 13, 17, 64, dtype=torch.bfloat16)
    past = torch.randn(2, 13, 17, 64, dtype=torch.bfloat16)
    skip = torch.randn(2, 13, 17, 64, dtype=torch.bfloat16)
    w = torch.randn(64, 128, 3, 3, dtype=torch.bfloat16) * 0.05
    b = torch.randn(64, dtype=torch.bfloat16) * 0.1
    wp, bp = rsa.pack_conv2d_3x3_c64(w, b)
    out = rsa.conv2d_3x3_wmma_bf16(x, wp, bp, 64, skip_nhwc=skip, past_nhwc=past, pad_mode=1, act_mode=1, out_nhwc=True)
    x_cat = torch.cat([x, past], dim=-1).permute(0, 3, 1, 2).contiguous()
    ref = F.relu(F.conv2d(F.pad(x_cat, (1, 1, 1, 1), mode="replicate"), w, b) + skip.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9999, f"CPU conv2d fallback parity failed: {cos}"

    # 3D WMMA packed path (kt=3)
    x3 = torch.randn(1, 32, 5, 11, 13, dtype=torch.bfloat16)
    w3 = torch.randn(64, 32, 3, 3, 3, dtype=torch.bfloat16) * 0.05
    b3 = torch.randn(64, dtype=torch.bfloat16) * 0.1
    wp3 = rsa.pack_conv3d_3x3x3_c64(w3)
    out3 = rsa.conv3d_3x3x3_wmma_bf16(x3, wp3, b3.float(), 64, kt=3)
    ref3 = F.conv3d(x3, w3, b3, stride=1, padding=(0, 1, 1))
    cos3 = F.cosine_similarity(out3.float().flatten(), ref3.float().flatten(), dim=0).item()
    assert cos3 > 0.9999, f"CPU conv3d fallback parity failed: {cos3}"

    # 2D temporal unroll fallback
    out_u = rsa.conv3d_2d_temporal_fallback(x3, w3, b3, (1, 1, 1), (0, 1, 1), (1, 1, 1), 1)
    cos_u = F.cosine_similarity(out_u.float().flatten(), ref3.float().flatten(), dim=0).item()
    assert cos_u > 0.9999, f"conv3d_2d_temporal_fallback parity failed: {cos_u}"


def test_fused_dit_ops_cpu() -> None:
    torch.manual_seed(19)
    qkv = torch.randn(32, 3, 4, 128, dtype=torch.bfloat16)
    q_view = qkv.unbind(1)[0]
    w_rms = torch.randn(128, dtype=torch.bfloat16)
    out_rms = rsa.rmsnorm_d128_bf16(q_view, w_rms, 1e-6)
    ref_rms = (q_view.float() * torch.rsqrt(q_view.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w_rms.float()).to(torch.bfloat16)
    assert F.cosine_similarity(out_rms.float().flatten(), ref_rms.float().flatten(), dim=0).item() > 0.9999

    x1536 = torch.randn(16, 1536, dtype=torch.bfloat16)
    g1536 = torch.randn(1536, dtype=torch.bfloat16)
    b1536 = torch.randn(1536, dtype=torch.bfloat16)
    out_ra = rsa.rmsnorm_act_bf16(x1536, g1536, apply_silu=True)
    assert out_ra.shape == x1536.shape
    out_ln = rsa.layernorm_1536_bf16(x1536, g1536, b1536)
    ref_ln = F.layer_norm(x1536.float(), (1536,), g1536.float(), b1536.float(), 1e-6).to(torch.bfloat16)
    assert F.cosine_similarity(out_ln.float().flatten(), ref_ln.float().flatten(), dim=0).item() > 0.9999

    # RoPE in-place
    q0 = torch.randn(12, 4, 128, dtype=torch.bfloat16)
    k0 = torch.randn(12, 4, 128, dtype=torch.bfloat16)
    freqs = torch.randn(12, 126, dtype=torch.float32)
    q1, k1 = rsa.rope_qk_inplace_bf16(q0.clone(), k0.clone(), torch.cos(freqs), torch.sin(freqs))
    assert torch.equal(q1[..., 126:], q0[..., 126:])
    assert torch.equal(k1[..., 126:], k0[..., 126:])

    # FP8 -> BF16
    w_fp8 = torch.randn(32, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    assert torch.equal(rsa.fp8_e4m3fn_to_bf16(w_fp8).view(torch.uint16), w_fp8.to(torch.bfloat16).view(torch.uint16))

    # WindowPartition + WindowReverse roundtrip
    B, f, h, w = 1, 2, 8, 8
    L = f * h * w
    qkv_w = torch.randn(B, L, 4608, dtype=torch.bfloat16)
    cs = torch.zeros(L, 128, dtype=torch.float32)
    cs[:, 0::2] = 1.0  # cos=1, sin=0 -> identity rotation
    _, _, v_win = rsa.fused_qkv_rmsnorm_rope_winpart_1536(qkv_w, g1536, g1536, cs, f, h, w)
    v_rev = rsa.fused_winrev_1536(v_win, B, f, h, w)
    assert torch.equal(v_rev, qkv_w[:, :, 3072:].contiguous())

    # Gather 3x3 replicate
    seq = torch.randn(6, 5, 7, 16, dtype=torch.bfloat16)
    col = rsa.gather_3x3_replicate_nhwc_bf16(seq, kt=1)
    assert col.shape == (2 * 5 * 7, 9 * 16)

    # RoPE shape guards reject truncated upstream cos_sin tables (e.g., Wan2.1 >1024 latent frames -> 42 dims)
    bad_cs = torch.randn(L, 42, 2, dtype=torch.float32)
    try:
        rsa.fused_qkv_rmsnorm_rope_winpart_1536(qkv_w, g1536, g1536, bad_cs, f=f, h=h, w=w)
        raise AssertionError("Expected ValueError on truncated cos_sin_f32")
    except ValueError:
        pass

    q_bad = torch.randn(16, 4, 64, dtype=torch.bfloat16)
    try:
        rsa.rope_qk_inplace_bf16(q_bad, None, torch.randn(12, 64), torch.randn(12, 64))
        raise AssertionError("Expected ValueError on mismatched cos_f32 length")
    except ValueError:
        pass


def test_adapters_and_memory_guards_cpu() -> None:
    # 1. KV window clone releases parent storage
    big = torch.randn(1, 512, 12, 128, dtype=torch.bfloat16)
    trimmed = clone_kv_window(big, keep_tokens=64, dim=1)
    assert trimmed.shape == (1, 64, 12, 128)
    assert trimmed.untyped_storage().nbytes() == trimmed.numel() * trimmed.element_size()

    # 2. Oversized slice-view memory guard on mock InflatedCausalConv3d
    class InflatedCausalConv3d(nn.Conv3d):
        def __init__(self):
            super().__init__(16, 64, kernel_size=(3, 3, 3), stride=1, padding=(0, 1, 1))
            self.temporal_padding = 1
            self.memory = None
            self.memory_device = "cpu"

        def forward(self, input, memory_state=None):
            # Simulate upstream slice-view leak: view of last 2 frames keeps all 7 frames pinned!
            self.memory = input[:, :, -2:].detach()
            return super().forward(input)

    vae = nn.Sequential(InflatedCausalConv3d())
    stats = patch_seedvr2_vae(vae, disable_cudnn_on_rocm=False)
    assert stats["wmma_3d"] == 1 and stats["memory_view_guard"] == 1

    x = torch.randn(1, 16, 7, 8, 8)
    _ = vae[0](x)
    mem = vae[0].memory
    assert mem is not None and mem.shape == (1, 16, 2, 8, 8)
    assert mem.untyped_storage().nbytes() == mem.numel() * mem.element_size(), "Slice-view leak not detached!"

    # 3. SeedVR2 DiT patch smoke test on mock AdaSingle + FP8 Linear
    class AdaSingle(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 16
            self.layers = ["out"]
            self.out_shift = nn.Parameter(torch.zeros(16))
            self.out_scale = nn.Parameter(torch.ones(16))

        def forward(self, *args, **kwargs):
            raise NotImplementedError

    dit = nn.Module()
    dit.ada = AdaSingle()
    dit.fp8_lin = nn.Linear(16, 16, bias=False)
    dit.fp8_lin.weight = nn.Parameter(torch.randn(16, 16).to(torch.float8_e4m3fn), requires_grad=False)
    dstats = patch_seedvr2_dit(dit)
    assert dstats["ada"] == 1 and dstats["fp8_linear"] == 1
    hid = torch.ones(8, 16, dtype=torch.bfloat16)
    emb = torch.zeros(1, 6 * 16, dtype=torch.bfloat16)
    out_ada = dit.ada(hid, emb, "out", "in", hid_len=torch.tensor([8]))
    assert out_ada.shape == (8, 16)

    # 4. Wan2.1 / FlashVSR temporal RoPE table extension (>4096 video frames guard)
    dim_f = 44  # 128 - 2 * (128 // 3)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim_f, 2, dtype=torch.float64)[: dim_f // 2] / dim_f))
    f_1024 = torch.polar(torch.ones(1024, dim_f // 2, dtype=torch.float64), torch.outer(torch.arange(1024, dtype=torch.float64), inv_freq))
    h_1024 = torch.ones(1024, 21, dtype=torch.complex128)
    w_1024 = torch.ones(1024, 21, dtype=torch.complex128)
    wan_dit = nn.Module()
    wan_dit.freqs = (f_1024.clone(), h_1024, w_1024)
    rep = rsa.enable_flashvsr_rdna3_ops(dit=wan_dit, install_shim=False, min_rope_frames=8192)
    assert rep["rope_freqs_extended"] is True
    assert wan_dit.freqs[0].shape == (8192, 22)
    assert torch.equal(wan_dit.freqs[0][:1024], f_1024), "Extended RoPE diverged from original [0:1024]"
    assert torch.allclose(wan_dit.freqs[0][1024:].abs(), torch.ones(8192 - 1024, 22, dtype=torch.float64), atol=1e-12)
    assert rsa.extend_wan_rope_freqs(wan_dit, min_latent_frames=8192) is False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CPU fallback parity tests for rdna3_sparse_attn.")
    parser.parse_args()

    print(f"rdna3_sparse_attn v{rsa.__version__} — CPU Fallback & Adapter Test Suite", flush=True)
    tests = [
        test_sparse_and_dense_attn_cpu,
        test_radix_topk_cpu,
        test_wmma_conv_cpu,
        test_fused_dit_ops_cpu,
        test_adapters_and_memory_guards_cpu,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print("ALL CPU FALLBACK TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
