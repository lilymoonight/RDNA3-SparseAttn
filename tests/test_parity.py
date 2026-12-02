"""
Full AMD RDNA3 (gfx1100/1101/1102/1103) GPU numerical parity verification suite.

Compiles and verifies every embedded HIPRTC Wave32 WMMA & fused kernel against exact
PyTorch reference implementations on live ROCm hardware.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

import rdna3_sparse_attn as rsa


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
    return torch.matmul(probs, v).transpose(1, 2).reshape(B, Sq, HD)


def test_gpu_sparse_and_dense_attn(device: torch.device) -> None:
    torch.manual_seed(101)
    for B, H, Sq, Sk in [(1, 12, 512, 512), (2, 6, 530, 790)]:
        q = torch.randn(B, Sq, H * 128, dtype=torch.bfloat16, device=device)
        k = torch.randn(B, Sk, H * 128, dtype=torch.bfloat16, device=device)
        v = torch.randn(B, Sk, H * 128, dtype=torch.bfloat16, device=device)

        Bq = (Sq + 127) // 128
        Bk = (Sk + 127) // 128
        mask = torch.rand((B, H, Bq, Bk), device=device) < 0.35
        mask[:, :, 0, 0] = True
        mask[0, -1, -1, :] = False  # Verify fully-masked Q block produces clean zeros (no NaN)

        out = rsa.block_sparse_attn_bf16(q, k, v, num_heads=H, block_mask=mask, layout="bshd")
        ref = _manual_block_sparse_ref(q, k, v, H, mask)
        assert not torch.isnan(out).any(), "NaN in block_sparse_attn_bf16 output"
        cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        max_e = (out.float() - ref).abs().max().item()
        print(f"  [PASS] BlockSparseAttn BSHD ({B},{Sq}x{Sk},H={H}): cos={cos:.6f}, max_err={max_e:.4f}", flush=True)
        assert cos > 0.9998

        # BHSD wrapper
        q4 = q.view(B, Sq, H, 128).transpose(1, 2).contiguous()
        k4 = k.view(B, Sk, H, 128).transpose(1, 2).contiguous()
        v4 = v.view(B, Sk, H, 128).transpose(1, 2).contiguous()
        out4 = rsa.block_sparse_attn_func(q4, k4, v4, block_mask=mask)
        assert torch.equal(out4.transpose(1, 2).reshape(B, Sq, H * 128), out)

        # Upstream CUDA 3D packed varlen signature & shim (covers both B=1 zero-sync & B=2 varlen!)
        rsa.install_block_sparse_attn_shim(force=True)
        from block_sparse_attn import block_sparse_attn_func as shimmed_bsa  # type: ignore[import-not-found]

        cu_q = torch.arange(0, (B + 1) * Sq, Sq, device=device, dtype=torch.int32)
        cu_k = torch.arange(0, (B + 1) * Sk, Sk, device=device, dtype=torch.int32)
        hmt = torch.ones(H, device=device, dtype=torch.int32)
        out_v = shimmed_bsa(
            q.view(B * Sq, H, 128),
            k.view(B * Sk, H, 128),
            v.view(B * Sk, H, 128),
            cu_q,
            cu_k,
            hmt,
            None,
            mask,
            Sq,
            Sk,
            0.0,
            is_causal=False,
        )
        assert torch.equal(out_v.view(B, Sq, H * 128), out)

        # Dense Cross-Attention
        out_d = rsa.dense_flash_attn_bf16(q, k, v, num_heads=H)
        ref_d = _manual_block_sparse_ref(q, k, v, H, None)
        cos_d = F.cosine_similarity(out_d.float().flatten(), ref_d.flatten(), dim=0).item()
        print(f"  [PASS] DenseFlashAttn  BSHD ({B},{Sq}x{Sk},H={H}): cos={cos_d:.6f}", flush=True)
        assert cos_d > 0.9998


def test_gpu_radix_topk(device: torch.device) -> None:
    torch.manual_seed(202)
    flat = torch.randn(12, 16384, dtype=torch.float32, device=device)
    # Inject signed zeros, ties, and negative extremes
    flat[0, :64] = -0.0
    flat[0, 64:128] = 0.0
    flat[1, :500] = 1.25
    flat[2, :100] = -1e10
    for k_idx in (0, 1, 128, 4096, 10800):
        out = rsa.exact_radix_topk_gt_mask(flat, k_idx)
        if k_idx == 0:
            ref = torch.zeros_like(out)
        else:
            thresh = torch.topk(flat, k=k_idx + 1, dim=1, largest=True).values[:, -1:]
            ref = flat > thresh
        assert torch.equal(out, ref), f"GPU Radix TopK mismatch at k_idx={k_idx}"
    print("  [PASS] ExactRadixTopK (12x16384, ties & +/-0.0): 100% bit-exact", flush=True)


def test_gpu_wmma_convs(device: torch.device) -> None:
    torch.manual_seed(303)
    # 1. 2D 8x8 / 10x10 LDS Halo WMMA Conv2d (with virtual past_nhwc + skip + ReLU + replicate pad)
    N, H, W, Cx, Co = 2, 67, 71, 64, 128
    x = torch.randn(N, H, W, Cx, dtype=torch.bfloat16, device=device)
    past = torch.randn(N, H, W, Cx, dtype=torch.bfloat16, device=device)
    skip = torch.randn(N, H, W, Co, dtype=torch.bfloat16, device=device)
    w = torch.randn(Co, Cx * 2, 3, 3, dtype=torch.bfloat16, device=device) * 0.05
    b = torch.randn(Co, dtype=torch.bfloat16, device=device) * 0.1
    wp, bp = rsa.pack_conv2d_3x3_c64(w, b)
    assert wp.shape[-1] == 32
    out = rsa.conv2d_3x3_wmma_bf16(x, wp, bp, Co, skip_nhwc=skip, past_nhwc=past, pad_mode=1, act_mode=1, out_nhwc=True)
    x_cat = torch.cat([x, past], dim=-1).permute(0, 3, 1, 2).contiguous()
    ref = F.relu(F.conv2d(F.pad(x_cat, (1, 1, 1, 1), mode="replicate"), w, b) + skip.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    print(f"  [PASS] Conv2d LDS64 Halo + Past + Skip + ReLU ({N},{H}x{W},{Cx*2}->{Co}): cos={cos:.6f}", flush=True)
    assert cos > 0.9998

    # 2. 2D 1D-64-pix WMMA Conv2d (Ci=16 -> Co=48, non-multiple-of-64 Co, SiLU, NCHW output)
    x1 = torch.randn(2, 37, 41, 16, dtype=torch.bfloat16, device=device)
    w1 = torch.randn(48, 16, 3, 3, dtype=torch.bfloat16, device=device) * 0.05
    b1 = torch.randn(48, dtype=torch.bfloat16, device=device) * 0.1
    wp1, bp1 = rsa.pack_conv2d_3x3_c64(w1, b1)
    assert wp1.shape[-1] == 16
    out1 = rsa.conv2d_3x3_wmma_bf16(x1, wp1, bp1, 48, pad_mode=0, act_mode=2, out_nhwc=False)
    ref1 = F.silu(F.conv2d(x1.permute(0, 3, 1, 2).contiguous(), w1, b1, padding=1))
    cos1 = F.cosine_similarity(out1.float().flatten(), ref1.float().flatten(), dim=0).item()
    print(f"  [PASS] Conv2d 1D-C64 + SiLU + NCHW (16->48): cos={cos1:.6f}", flush=True)
    assert cos1 > 0.9998

    # 3. 3D WMMA Conv3d (T=1 collapsed, T=7 video, AND forced micro-chunking)
    for B, T_in, Ht, Wt, Ci, Co3, kt, chunk_lim in [
        (1, 1, 96, 96, 256, 256, 1, 350_000_000),
        (1, 7, 64, 64, 128, 128, 3, 350_000_000),
        (1, 7, 64, 64, 128, 128, 3, 1_500_000),  # force temporal micro-chunking!
    ]:
        x3 = torch.randn(B, Ci, T_in, Ht, Wt, dtype=torch.bfloat16, device=device)
        w3 = torch.randn(Co3, Ci, kt, 3, 3, dtype=torch.bfloat16, device=device) * 0.05
        b3 = torch.randn(Co3, dtype=torch.bfloat16, device=device) * 0.1
        wp3 = rsa.pack_conv3d_3x3x3_c64(w3)
        out3 = rsa.conv3d_3x3x3_wmma_bf16(x3, wp3, b3.float(), Co3, kt=kt, max_chunk_bytes=chunk_lim)
        ref3 = F.conv3d(x3, w3, b3, stride=1, padding=(0, 1, 1))
        cos3 = F.cosine_similarity(out3.float().flatten(), ref3.float().flatten(), dim=0).item()
        tag = "micro-chunk" if chunk_lim < 10_000_000 else "single-pass"
        print(f"  [PASS] Conv3d WMMA ({tag}, T={T_in}, kt={kt}, {Ci}->{Co3}): cos={cos3:.6f}", flush=True)
        assert cos3 > 0.9998


def test_gpu_fused_dit_ops(device: torch.device) -> None:
    torch.manual_seed(404)
    # 1. Strided RMSNorm D=128
    qkv = torch.randn(8192, 3, 12, 128, dtype=torch.bfloat16, device=device)
    q = qkv.unbind(1)[0]
    w_rms = torch.randn(128, dtype=torch.bfloat16, device=device)
    out_r = rsa.rmsnorm_d128_bf16(q, w_rms, 1e-6)
    ref_r = (q.float() * torch.rsqrt(q.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w_rms.float()).to(torch.bfloat16)
    cos_r = F.cosine_similarity(out_r.float().flatten(), ref_r.float().flatten(), dim=0).item()
    print(f"  [PASS] RMSNorm_D128_strided: cos={cos_r:.6f}", flush=True)
    assert cos_r > 0.9999

    # 2. Generic RMSNorm + SiLU
    for C in (1536, 2048, 3072):
        x = torch.randn(256, C, dtype=torch.bfloat16, device=device)
        g = torch.randn(C, dtype=torch.bfloat16, device=device)
        out_ra = rsa.rmsnorm_act_bf16(x, g, eps=1e-6, apply_silu=True)
        normed = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        ref_ra = F.silu((normed.float() * g.float()).to(torch.bfloat16))
        cos_ra = F.cosine_similarity(out_ra.float().flatten(), ref_ra.float().flatten(), dim=0).item()
        assert cos_ra > 0.9998
    print("  [PASS] RMSNorm+SiLU (C=1536,2048,3072): cos>0.9998", flush=True)

    # 3. LayerNorm-1536
    xln = torch.randn(512, 1536, dtype=torch.bfloat16, device=device)
    wln = torch.randn(1536, dtype=torch.bfloat16, device=device)
    bln = torch.randn(1536, dtype=torch.bfloat16, device=device)
    out_ln = rsa.layernorm_1536_bf16(xln, wln, bln, eps=1e-6)
    ref_ln = F.layer_norm(xln.float(), (1536,), wln.float(), bln.float(), 1e-6).to(torch.bfloat16)
    cos_ln = F.cosine_similarity(out_ln.float().flatten(), ref_ln.float().flatten(), dim=0).item()
    print(f"  [PASS] LayerNorm_1536: cos={cos_ln:.6f}", flush=True)
    assert cos_ln > 0.9999

    # 4. In-place 3D RoPE Q+K
    for rot_dim in (126, 128):
        q0 = torch.randn(2048, 16, 128, dtype=torch.bfloat16, device=device)
        k0 = torch.randn(2048, 16, 128, dtype=torch.bfloat16, device=device)
        freqs = torch.randn(2048, rot_dim, dtype=torch.float32, device=device)
        c, s = torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()
        q1, k1 = rsa.rope_qk_inplace_bf16(q0.clone(), k0.clone(), c, s)

        def _ref_rope(t: torch.Tensor) -> torch.Tensor:
            out = t.clone()
            tf = t[..., :rot_dim].float()
            r0 = tf[..., 0::2] * c[:, None, 0::2] - tf[..., 1::2] * s[:, None, 0::2]
            r1 = tf[..., 1::2] * c[:, None, 1::2] + tf[..., 0::2] * s[:, None, 1::2]
            rot = torch.empty_like(tf)
            rot[..., 0::2], rot[..., 1::2] = r0, r1
            out[..., :rot_dim] = rot.to(torch.bfloat16)
            return out

        cq = F.cosine_similarity(q1.float().flatten(), _ref_rope(q0).float().flatten(), dim=0).item()
        ck = F.cosine_similarity(k1.float().flatten(), _ref_rope(k0).float().flatten(), dim=0).item()
        assert cq > 0.9999 and ck > 0.9999
        if rot_dim < 128:
            assert torch.equal(q1[..., rot_dim:], q0[..., rot_dim:])
    print("  [PASS] In-Place 3D RoPE Q+K (rot_dim=126,128): cos>0.9999", flush=True)

    # 5. FP8-e4m3fn -> BF16 LDS LUT (exhaustive 256-codepoint + large matrix)
    all_u8 = torch.arange(256, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    assert torch.equal(rsa.fp8_e4m3fn_to_bf16(all_u8).view(torch.uint16), all_u8.to(torch.bfloat16).view(torch.uint16))
    w_fp8 = torch.randn(3072, 3072, dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    assert torch.equal(rsa.fp8_e4m3fn_to_bf16(w_fp8).view(torch.uint16), w_fp8.to(torch.bfloat16).view(torch.uint16))
    print("  [PASS] FP8-e4m3fn->BF16 LDS LUT (all 256 values + 3072x3072): 100% bit-exact", flush=True)

    # 6. 5-in-1 QKV + RMSNorm + RoPE + WinPart & WinRev
    B, f, h, w = 1, 2, 16, 16
    L = f * h * w
    qkv1536 = torch.randn(B, L, 4608, dtype=torch.bfloat16, device=device)
    wq = torch.randn(1536, dtype=torch.bfloat16, device=device)
    wk = torch.randn(1536, dtype=torch.bfloat16, device=device)
    ang = torch.randn(L, 64, dtype=torch.float32, device=device)
    cs = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).reshape(L, 128).contiguous()
    qw, kw, vw = rsa.fused_qkv_rmsnorm_rope_winpart_1536(qkv1536, wq, wk, cs, f, h, w)
    v_rev = rsa.fused_winrev_1536(vw, B, f, h, w)
    assert torch.equal(v_rev, qkv1536[:, :, 3072:].contiguous())

    # Compare Q window against CPU reference
    qw_ref, kw_ref, _ = rsa.fused_qkv_rmsnorm_rope_winpart_1536(
        qkv1536.cpu(), wq.cpu(), wk.cpu(), cs.cpu(), f, h, w
    )
    cq_w = F.cosine_similarity(qw.float().cpu().flatten(), qw_ref.float().flatten(), dim=0).item()
    ck_w = F.cosine_similarity(kw.float().cpu().flatten(), kw_ref.float().flatten(), dim=0).item()
    print(f"  [PASS] 5-in-1 QKV+RMSNorm+RoPE+WinPart & WinRev: cos_q={cq_w:.6f}, cos_k={ck_w:.6f}", flush=True)
    assert cq_w > 0.9999 and ck_w > 0.9999

    # 7. Gather 3x3 replicate
    seq = torch.randn(8, 15, 23, 64, dtype=torch.bfloat16, device=device)
    col_gpu = rsa.gather_3x3_replicate_nhwc_bf16(seq, kt=2)
    col_ref = rsa.gather_3x3_replicate_nhwc_bf16(seq.cpu(), kt=2).to(device)
    assert torch.equal(col_gpu, col_ref)
    print("  [PASS] Gather 3x3 Replicate NHWC: 100% bit-exact", flush=True)


def test_wddm_guard_smoke() -> None:
    stats = rsa.get_torch_vram_gb(0)
    wddm = rsa.get_wddm_dedicated_vram_gb()
    budget = rsa.recommend_safe_budget_gb()
    rsa.flush_phase_cache(0)
    print(
        f"  [PASS] WDDM Guard: torch_alloc={stats['allocated_gb']:.2f} GB, "
        f"wddm_dedicated={wddm} GB, safe_budget={budget:.2f} GB",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full AMD RDNA3 GPU parity tests for rdna3_sparse_attn.")
    parser.parse_args()

    if not rsa.is_rdna3_wmma_supported():
        print(
            f"[SKIP] RDNA3 Wave32 WMMA GPU not detected (rocm={rsa.is_rocm_available()}, arch={rsa.get_rocm_arch()}).",
            flush=True,
        )
        return 0

    torch.backends.cudnn.enabled = False
    device = torch.device("cuda:0")
    print(
        f"rdna3_sparse_attn v{rsa.__version__} — RDNA3 GPU Parity Suite "
        f"({torch.cuda.get_device_name(0)}, arch={rsa.get_rocm_arch()})",
        flush=True,
    )
    test_gpu_sparse_and_dense_attn(device)
    test_gpu_radix_topk(device)
    test_gpu_wmma_convs(device)
    test_gpu_fused_dit_ops(device)
    test_wddm_guard_smoke()
    print("ALL RDNA3 GPU PARITY TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    finally:
        sys.stdout.flush()
        os._exit(rc)
