"""
Decoupled runtime adapter for FlashVSR / FlashVSR+ (v1.1 & Base) on AMD RDNA3 ROCm.

Provides clean, zero-vendoring patchers and helpers:
  - `flashvsr_block_sparse_attention`: zero-copy BSHD Wave32 WMMA Block-Sparse FlashAttention-2
    replacing CUDA-only `block_sparse_attn`.
  - `patch_flashvsr_lq_proj`: replaces `Causal_LQ4x_Proj` slow 3D CausalConv3d + unfused RMSNorm
    + SiLU with `gather_3x3_replicate_nhwc_bf16` + rocBLAS GEMM + fused RMSNorm+SiLU.
  - `patch_flashvsr_tcdecoder`: upgrades `TCDecoder` (`TAEHV`) to 100% resident NHWC execution
    with 2D 8x8 / 10x10 LDS halo Wave32 WMMA Conv2d, virtual `past_nhwc` concat, algebraic
    `TGrow` <-> `Upsample` commutation, and 1-frame high-res tail micro-batching (~1.4 GB peak).
  - `clone_kv_window`: eliminates streaming KV-cache view leaks (`k_w[-keep:].clone()`).
  - `extend_wan_rope_freqs`: extends Wan2.1/FlashVSR's default 1024-latent-frame (4096-frame)
    3D RoPE table so long streaming videos do not suffer silent PyTorch `view(..., 0)` truncation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..fused_dit_ops import gather_3x3_replicate_nhwc_bf16, rmsnorm_act_bf16
from ..sparse_attn import block_sparse_attn_bf16, install_block_sparse_attn_shim
from ..wmma_conv import conv2d_3x3_wmma_bf16, pack_conv2d_3x3_c64


def flashvsr_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    block_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in zero-copy BSHD Wave32 WMMA Block-Sparse / Dense FlashAttention-2 for FlashVSR."""
    return block_sparse_attn_bf16(q, k, v, num_heads=num_heads, block_mask=block_mask, layout="bshd")


def clone_kv_window(kv_tensor: torch.Tensor, keep_tokens: int, dim: int = 1) -> torch.Tensor:
    """
    Slice the trailing `keep_tokens` from a streaming KV cache and `.clone()` it so the
    evicted historical tensor storage is released instead of leaking VRAM across long videos.
    """
    if kv_tensor.size(dim) <= keep_tokens:
        return kv_tensor
    slc = [slice(None)] * kv_tensor.ndim
    slc[dim] = slice(-keep_tokens, None)
    return kv_tensor[tuple(slc)].contiguous().clone()


def extend_wan_rope_freqs(
    dit: nn.Module,
    min_latent_frames: int = 8192,
    theta: float = 10000.0,
) -> bool:
    """
    Extend Wan2.1 / FlashVSR's precomputed 3D temporal RoPE table (`dit.freqs[0]`) when its
    length is shorter than `min_latent_frames`.

    Upstream Wan2.1 defaults to `end=1024` latent frames (~4096 video frames = 2m44s @ 25fps).
    Past index 1024, `dit.freqs[0][t:t+2].view(2, 1, 1, -1)` silently resolves `-1` to `0` in
    PyTorch instead of raising an IndexError, truncating RoPE from 64 to 42 dims and corrupting
    or crashing streaming inference on long videos.
    """
    freqs = getattr(dit, "freqs", None)
    if not isinstance(freqs, (tuple, list)) or len(freqs) != 3:
        return False
    f_freqs, h_freqs, w_freqs = freqs
    if not (isinstance(f_freqs, torch.Tensor) and f_freqs.ndim == 2 and f_freqs.is_complex()):
        return False
    if f_freqs.shape[0] >= min_latent_frames:
        return False

    dim_f = int(f_freqs.shape[1]) * 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim_f, 2, dtype=torch.float64)[: (dim_f // 2)] / dim_f))
    angles = torch.outer(torch.arange(int(min_latent_frames), dtype=torch.float64), inv_freq)
    new_f = torch.polar(torch.ones_like(angles), angles).to(device=f_freqs.device, dtype=f_freqs.dtype)
    dit.freqs = (new_f, h_freqs, w_freqs)
    return True


def patch_flashvsr_lq_proj(lq_proj: nn.Module) -> bool:
    """
    Patch `Causal_LQ4x_Proj` in-place to use vectorized 128-bit 3x3 replicate-gather +
    rocBLAS BF16 GEMM + fused RMSNorm+SiLU + fused multi-layer Linear projection.
    """
    if getattr(lq_proj, "_rdna3_patched", False):
        return True

    dev = next(lq_proj.parameters()).device

    def _pack_kt4_gemm(conv3d: nn.Conv3d):
        w5 = conv3d.weight.detach().to(device=dev, dtype=torch.bfloat16)
        c_out, c_in, _, _, _ = w5.shape
        w_slices = [
            w5[:, :, kt, :, :].permute(2, 3, 1, 0).reshape(9 * c_in, c_out).contiguous()
            for kt in range(4)
        ]
        b_bf16 = (
            conv3d.bias.detach().to(device=dev, dtype=torch.bfloat16).view(1, c_out).contiguous()
            if conv3d.bias is not None
            else None
        )
        return w_slices, b_bf16, c_out

    w1_kt, b1_bf16, cout1 = _pack_kt4_gemm(lq_proj.conv1)
    w2_kt, b2_bf16, cout2 = _pack_kt4_gemm(lq_proj.conv2)
    g1_bf16 = lq_proj.norm1.gamma.detach().to(device=dev, dtype=torch.bfloat16).reshape(-1).contiguous()
    g2_bf16 = lq_proj.norm2.gamma.detach().to(device=dev, dtype=torch.bfloat16).reshape(-1).contiguous()
    fused_w = torch.cat([l.weight.detach().to(dev, torch.bfloat16) for l in lq_proj.linear_layers], dim=0).contiguous()
    fused_b = torch.cat([l.bias.detach().to(dev, torch.bfloat16) for l in lq_proj.linear_layers], dim=0).contiguous()
    layer_num = int(lq_proj.layer_num)

    def _run_conv3d_kt4_gemm(x_nhwc: torch.Tensor, cache_nhwc: Optional[torch.Tensor], w_kt, b_vec, c_out: int):
        if cache_nhwc is not None:
            seq = torch.cat([cache_nhwc, x_nhwc], dim=0)
        else:
            seq = torch.cat([x_nhwc[:1].expand(2, -1, -1, -1), x_nhwc], dim=0)
        new_cache = x_nhwc[-2:].clone()
        T_pad, H, W, C_in = seq.shape
        T_out = (T_pad - 4) // 2 + 1
        M = T_out * H * W

        col_buf = torch.empty((M, 9 * C_in), device=dev, dtype=torch.bfloat16)
        out = torch.empty((M, c_out), device=dev, dtype=torch.bfloat16)

        for kt in range(4):
            gather_3x3_replicate_nhwc_bf16(seq, kt=kt, t_out=T_out, out=col_buf)
            if kt == 0:
                if b_vec is not None:
                    torch.addmm(b_vec, col_buf, w_kt[0], out=out)
                else:
                    torch.mm(col_buf, w_kt[0], out=out)
            else:
                out.addmm_(col_buf, w_kt[kt])

        del col_buf, seq
        return out.view(T_out, H, W, c_out), new_cache

    def _fast_stream_forward(video_clip: torch.Tensor):
        if not hasattr(lq_proj, "cache") or lq_proj.cache is None:
            lq_proj.clear_cache()
        if lq_proj.clip_idx == 0:
            first_frame = video_clip[:, :, :1, :, :].repeat(1, 1, 3, 1, 1)
            vc = torch.cat([first_frame, video_clip], dim=2)
            _, _, T, Hf, Wf = vc.shape
            h, w = Hf // 16, Wf // 16
            x_nhwc = vc.squeeze(0).view(3, T, h, 16, w, 16).permute(1, 2, 4, 0, 3, 5).reshape(T, h, w, 768).contiguous()
            x1_nhwc, c1 = _run_conv3d_kt4_gemm(x_nhwc, lq_proj.cache.get("conv1_nhwc"), w1_kt, b1_bf16, cout1)
            lq_proj.cache["conv1_nhwc"] = c1
            x1_nhwc = rmsnorm_act_bf16(x1_nhwc, g1_bf16, eps=1e-12, apply_silu=True)
            lq_proj.cache["conv2_nhwc"] = x1_nhwc[-2:].clone()
            lq_proj.clip_idx += 1
            return None

        _, _, T, Hf, Wf = video_clip.shape
        h, w = Hf // 16, Wf // 16
        x_nhwc = video_clip.squeeze(0).view(3, T, h, 16, w, 16).permute(1, 2, 4, 0, 3, 5).reshape(T, h, w, 768).contiguous()
        x1_nhwc, c1 = _run_conv3d_kt4_gemm(x_nhwc, lq_proj.cache.get("conv1_nhwc"), w1_kt, b1_bf16, cout1)
        lq_proj.cache["conv1_nhwc"] = c1
        x1_nhwc = rmsnorm_act_bf16(x1_nhwc, g1_bf16, eps=1e-12, apply_silu=True)
        x2_nhwc, c2 = _run_conv3d_kt4_gemm(x1_nhwc, lq_proj.cache.get("conv2_nhwc"), w2_kt, b2_bf16, cout2)
        del x1_nhwc
        lq_proj.cache["conv2_nhwc"] = c2
        x2_nhwc = rmsnorm_act_bf16(x2_nhwc, g2_bf16, eps=1e-12, apply_silu=True)
        out_tokens = x2_nhwc.reshape(1, -1, x2_nhwc.shape[-1])
        outputs = list(F.linear(out_tokens, fused_w, fused_b).chunk(layer_num, dim=-1))
        lq_proj.clip_idx += 1
        return outputs

    orig_clear = lq_proj.clear_cache

    def _fast_clear():
        orig_clear()
        lq_proj.cache["conv1_nhwc"] = None
        lq_proj.cache["conv2_nhwc"] = None

    lq_proj.stream_forward = _fast_stream_forward
    lq_proj.clear_cache = _fast_clear
    lq_proj.conv1 = None
    lq_proj.conv2 = None
    lq_proj.linear_layers = None
    lq_proj._rdna3_patched = True
    return True


def patch_flashvsr_tcdecoder(
    tcd: nn.Module,
    lat_step: int = 1,
    tail_frame_step: int = 1,
) -> bool:
    """
    Upgrade FlashVSR's `TCDecoder` (`TAEHV`) to 100% resident NHWC Wave32 WMMA execution:
      - 2D 8x8 spatial-tiled (10x10 LDS halo) 3x3 Conv2d with virtual `past_nhwc` concat
        and fused Skip + ReLU epilogues.
      - Exact algebraic commutation of `TGrow(1x1)` before `NearestUpsample(2x)` (4x fewer FLOPs).
      - Streaming `lat_step=1, tail_frame_step=1` micro-batching keeping peak VRAM < 1.5 GB.
    """
    if getattr(tcd, "_rdna3_tcdecoder_patched", False):
        return True

    dev = next(tcd.parameters()).device
    ops = []
    mem_slots: dict[int, Optional[torch.Tensor]] = {}

    for idx, layer in enumerate(tcd.decoder):
        cname = type(layer).__name__
        if cname == "Clamp":
            ops.append(("clamp", idx, None))
        elif isinstance(layer, nn.ReLU):
            if ops and ops[-1][0] == "conv_c64" and ops[-1][2]["act"] == 0:
                ops[-1][2]["act"] = 1
            else:
                ops.append(("relu", idx, None))
        elif isinstance(layer, nn.Conv2d):
            assert layer.kernel_size == (3, 3)
            if layer.in_channels % 16 == 0:
                wp, bp = pack_conv2d_3x3_c64(
                    layer.weight.to(dev), layer.bias.to(dev) if layer.bias is not None else None
                )
                if layer.out_channels >= 64 and layer.out_channels % 64 == 0:
                    ops.append(("conv_c64", idx, {"w": wp, "b": bp, "cout": layer.out_channels, "act": 0}))
                else:
                    # 1D 64-pix Wave32 WMMA supports arbitrary C_out (e.g., RGB C_out=3) directly to NCHW
                    # with zero MIOpen BF16 NaN risk and zero permute copy!
                    ops.append(("conv_rgb_wmma", idx, {"w": wp, "b": bp, "cout": layer.out_channels}))
            else:
                w_rgb = layer.weight.detach().to(dev, torch.bfloat16).contiguous()
                b_rgb = layer.bias.detach().to(dev, torch.bfloat16).contiguous() if layer.bias is not None else None
                ops.append(("conv_rgb_out", idx, {"w": w_rgb, "b": b_rgb}))
        elif cname == "MemBlock":
            c0, c1, c2 = layer.conv[0], layer.conv[2], layer.conv[4]
            w0, b0 = pack_conv2d_3x3_c64(c0.weight.to(dev), c0.bias.to(dev) if c0.bias is not None else None)
            w1, b1 = pack_conv2d_3x3_c64(c1.weight.to(dev), c1.bias.to(dev) if c1.bias is not None else None)
            w2, b2 = pack_conv2d_3x3_c64(c2.weight.to(dev), c2.bias.to(dev) if c2.bias is not None else None)
            sk_w = (
                layer.skip.weight.detach()
                .to(dev, torch.bfloat16)
                .view(layer.skip.out_channels, layer.skip.in_channels)
                .t()
                .contiguous()
                if isinstance(layer.skip, nn.Conv2d)
                else None
            )
            mem_slots[idx] = None
            ops.append(
                (
                    "memblock",
                    idx,
                    {"w0": w0, "b0": b0, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "cout": c2.out_channels, "sk_w": sk_w},
                )
            )
        elif isinstance(layer, nn.Upsample):
            sf = int(layer.scale_factor) if isinstance(layer.scale_factor, (int, float)) else int(layer.scale_factor[0])
            ops.append(("upsample", idx, sf))
        elif cname == "TGrow":
            wt = (
                layer.conv.weight.detach()
                .to(dev, torch.bfloat16)
                .view(layer.conv.out_channels, layer.conv.in_channels)
                .t()
                .contiguous()
            )
            tg_op = ("tgrow", idx, {"wt": wt, "stride": int(layer.stride)})
            # Pointwise 1x1 TGrow commutes with NearestUpsample(2x), cutting TGrow FLOPs & memory by 4x
            if ops and ops[-1][0] == "upsample":
                up_op = ops[-1]
                ops[-1] = tg_op
                ops.append(up_op)
            else:
                ops.append(tg_op)
        else:
            raise RuntimeError(f"Unsupported TCDecoder layer: {type(layer)}")

    last_mem_pos = max(i for i, op in enumerate(ops) if op[0] in ("memblock", "tgrow"))
    stem_ops = ops[: last_mem_pos + 1]
    tail_ops = ops[last_mem_pos + 1 :]

    def _run_op_seq(h_nhwc: torch.Tensor, seq_ops):
        for kind, idx, meta in seq_ops:
            if kind == "clamp":
                h_nhwc = torch.tanh(h_nhwc * (1.0 / 3.0)).mul_(3.0)
            elif kind == "relu":
                h_nhwc = F.relu(h_nhwc, inplace=True)
            elif kind == "conv_c64":
                h_nhwc = conv2d_3x3_wmma_bf16(h_nhwc, meta["w"], meta["b"], meta["cout"], act_mode=meta["act"], out_nhwc=True)
            elif kind == "memblock":
                prev = mem_slots[idx]
                if prev is None:
                    past = torch.zeros_like(h_nhwc[:1])
                    if h_nhwc.shape[0] > 1:
                        past = torch.cat([past, h_nhwc[:-1]], dim=0)
                else:
                    past = torch.cat([prev, h_nhwc[:-1]], dim=0) if h_nhwc.shape[0] > 1 else prev
                mem_slots[idx] = h_nhwc[-1:].clone()

                sk = (
                    h_nhwc
                    if meta["sk_w"] is None
                    else torch.matmul(h_nhwc.view(-1, h_nhwc.shape[-1]), meta["sk_w"]).view(
                        h_nhwc.shape[0], h_nhwc.shape[1], h_nhwc.shape[2], meta["cout"]
                    )
                )
                m = conv2d_3x3_wmma_bf16(
                    h_nhwc, meta["w0"], meta["b0"], meta["cout"], past_nhwc=past, act_mode=1, out_nhwc=True
                )
                del past
                m = conv2d_3x3_wmma_bf16(m, meta["w1"], meta["b1"], meta["cout"], act_mode=1, out_nhwc=True)
                h_nhwc = conv2d_3x3_wmma_bf16(
                    m, meta["w2"], meta["b2"], meta["cout"], skip_nhwc=sk, act_mode=1, out_nhwc=True
                )
                del m, sk
            elif kind == "upsample":
                sf = meta
                if sf > 1:
                    Tn, Hn, Wn, Cn = h_nhwc.shape
                    h_nhwc = (
                        h_nhwc.unsqueeze(2)
                        .unsqueeze(4)
                        .expand(Tn, Hn, sf, Wn, sf, Cn)
                        .reshape(Tn, Hn * sf, Wn * sf, Cn)
                        .contiguous()
                    )
            elif kind == "tgrow":
                Tn, Hn, Wn, Cn = h_nhwc.shape
                st = meta["stride"]
                grown = torch.matmul(h_nhwc.view(-1, Cn), meta["wt"])
                if st == 1:
                    h_nhwc = grown.view(Tn, Hn, Wn, Cn)
                else:
                    h_nhwc = grown.view(Tn, Hn, Wn, st, Cn).permute(0, 3, 1, 2, 4).reshape(Tn * st, Hn, Wn, Cn).contiguous()
                del grown
            elif kind == "conv_rgb_wmma":
                return conv2d_3x3_wmma_bf16(h_nhwc, meta["w"], meta["b"], meta["cout"], act_mode=0, out_nhwc=False)
            elif kind == "conv_rgb_out":
                with torch.backends.cudnn.flags(enabled=False):
                    return F.conv2d(h_nhwc.permute(0, 3, 1, 2).contiguous(), meta["w"], meta["b"], padding=1)
        return h_nhwc

    def _nhwc_decode_video(
        x: torch.Tensor,
        parallel: bool = False,
        show_progress_bar: bool = False,
        cond: Optional[torch.Tensor] = None,
    ):
        first_chunk = all(v is None for v in mem_slots.values())
        if cond is not None:
            x = torch.cat([tcd.pixel_shuffle(cond), x], dim=2)
        B, T, _, _, _ = x.shape
        assert B == 1, "Streaming NHWC TCDecoder adapter expects B=1"
        x_nhwc = x.squeeze(0).permute(0, 2, 3, 1).to(dtype=torch.bfloat16).contiguous()

        rgb_chunks = []
        for s_lat in range(0, T, max(1, int(lat_step))):
            h_nhwc = _run_op_seq(x_nhwc[s_lat : s_lat + max(1, int(lat_step))], stem_ops)
            if first_chunk and s_lat == 0 and getattr(tcd, "frames_to_trim", 0) > 0:
                h_nhwc = h_nhwc[tcd.frames_to_trim :]

            T_rem = h_nhwc.shape[0]
            step_t = max(1, int(tail_frame_step))
            for s0 in range(0, T_rem, step_t):
                rgb_chunks.append(_run_op_seq(h_nhwc[s0 : s0 + step_t], tail_ops))
            del h_nhwc
        del x_nhwc
        rgb_tchw = rgb_chunks[0] if len(rgb_chunks) == 1 else torch.cat(rgb_chunks, dim=0)
        return rgb_tchw.unsqueeze(0)

    orig_clean = tcd.clean_mem

    def _fast_clean_mem():
        orig_clean()
        for k in mem_slots:
            mem_slots[k] = None

    tcd.decode_video = _nhwc_decode_video
    tcd.clean_mem = _fast_clean_mem
    tcd.decoder = nn.Sequential()
    tcd._rdna3_tcdecoder_patched = True
    return True


def enable_flashvsr_rdna3_ops(
    pipe: Optional[object] = None,
    dit: Optional[nn.Module] = None,
    tcdecoder: Optional[nn.Module] = None,
    lq_proj: Optional[nn.Module] = None,
    install_shim: bool = True,
    lat_step: int = 1,
    tail_frame_step: int = 1,
    min_rope_frames: int = 8192,
) -> dict[str, object]:
    """
    One-call convenience helper to accelerate a FlashVSR / FlashVSR+ pipeline on AMD RDNA3.

    Automatically discovers `pipe.TCDecoder` and `pipe.denoising_model().LQ_proj_in` when
    passed a pipeline object, optionally installs the `block_sparse_attn` drop-in shim,
    and extends Wan2.1's temporal 3D RoPE table to `min_rope_frames` latent frames.
    """
    report: dict[str, object] = {
        "block_sparse_attn_shim": False,
        "tcdecoder_patched": False,
        "lq_proj_patched": False,
        "rope_freqs_extended": False,
    }
    if install_shim:
        report["block_sparse_attn_shim"] = install_block_sparse_attn_shim()

    if pipe is not None:
        if tcdecoder is None:
            cand_tcd = getattr(pipe, "TCDecoder", None) or getattr(pipe, "tcdecoder", None)
            if cand_tcd is not None and hasattr(cand_tcd, "decoder"):
                tcdecoder = cand_tcd
        if dit is None:
            dm = getattr(pipe, "denoising_model", None)
            dit = dm() if callable(dm) else (getattr(pipe, "dit", None) or dm)
        if lq_proj is None:
            lq_proj = getattr(pipe, "LQ_proj_in", None) or getattr(pipe, "lq_proj", None)

    if dit is not None and lq_proj is None:
        lq_proj = getattr(dit, "LQ_proj_in", None) or getattr(dit, "lq_proj", None)

    if dit is not None and min_rope_frames > 0:
        report["rope_freqs_extended"] = extend_wan_rope_freqs(dit, min_latent_frames=min_rope_frames)

    if tcdecoder is not None:
        report["tcdecoder_patched"] = patch_flashvsr_tcdecoder(
            tcdecoder, lat_step=lat_step, tail_frame_step=tail_frame_step
        )
    if lq_proj is not None:
        report["lq_proj_patched"] = patch_flashvsr_lq_proj(lq_proj)

    return report
