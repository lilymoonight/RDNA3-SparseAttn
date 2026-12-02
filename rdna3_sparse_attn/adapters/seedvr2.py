"""
Decoupled runtime monkeypatch adapter for SeedVR2 (3B FP16/BF16 & 7B FP8) on AMD RDNA3 ROCm.

Applies all verified RDNA3 speedups and correctness fixes purely at runtime via duck-typed
module inspection (no vendored third-party files, no manual edits to upstream repos):
  1. Zero-MIOpen, zero-workspace Wave32 WMMA 3D Convolutions (`conv3d_3x3x3_wmma_bf16`)
     + 1x1x1 GEMM + 2D temporal unroll in `video_vae_v3` (eliminates MIOpen Conv3d NaN bands).
  2. Automatic `InflatedCausalConv3d.memory` slice-view leak repair (clones oversized slice views
     so 7.5 GB of multi-frame input tensors are freed immediately instead of triggering WDDM swap).
  3. Algebraic `T=1` weight-sum collapse for single-frame image upscaling (3x fewer Conv3d FLOPs).
  4. Fast CPU stable `argsort` in `na.py` (350 ms -> 0.3 ms on ROCm) + `max_seqlen.item()` caching.
  5. Single-pass strided Wave32 RMSNorm (D=128), in-place 3D RoPE, `AdaSingle` B=1 zero-copy
     broadcasting, 256-entry LDS LUT FP8->BF16 dequantization, and 4096-token chunked MLP/SwiGLU.
"""

from __future__ import annotations

import math
import types
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..fused_dit_ops import fp8_e4m3fn_to_bf16, rmsnorm_d128_bf16, rope_qk_inplace_bf16
from ..runtime import is_rocm_available
from ..wmma_conv import conv3d_2d_temporal_fallback, conv3d_3x3x3_wmma_bf16, pack_conv3d_3x3x3_c64


def _fast_cpu_stable_argsort(idx: torch.Tensor) -> torch.Tensor:
    """Replace ROCm GPU's slow torch.argsort (~350 ms) with exact CPU stable argsort (~0.3 ms)."""
    return torch.argsort(idx.detach().cpu(), stable=True).to(idx.device, non_blocking=True)


def _is_memory_state_named(state: object, target_name: str) -> bool:
    name = getattr(state, "name", None)
    if isinstance(name, str):
        return name.upper() == target_name
    return str(state).upper().endswith(target_name)


def patch_seedvr2_na(
    na_module_names: Iterable[str] = ("src.models.dit_3b.na", "src.models.dit_7b.na"),
    compat_module_name: str = "src.optimization.compatibility",
    attention_module_names: Iterable[str] = ("src.models.dit_3b.attention", "src.models.dit_7b.attention"),
) -> int:
    """
    Patch SeedVR2's window-indexing `na` modules and optional SageAttention varlen wrapper to:
      1. Replace slow ROCm GPU `torch.argsort` with exact CPU stable `argsort`.
      2. Cache `max_seqlen_q/k.item()` host-sync values across layers.
    """
    patched = 0
    for mod_name in na_module_names:
        try:
            na_mod = __import__(mod_name, fromlist=["window_idx"])
        except Exception:
            continue
        if getattr(na_mod, "_rdna3_argsort_patched", False):
            continue

        orig_torch = na_mod.torch

        class _FastArgsortTorchProxy:
            def __getattr__(self, item: str):
                if item == "argsort":
                    return _fast_cpu_stable_argsort
                return getattr(orig_torch, item)

        na_mod.torch = _FastArgsortTorchProxy()
        na_mod._rdna3_argsort_patched = True
        patched += 1

    try:
        compat = __import__(compat_module_name, fromlist=["call_sage_attn_2_varlen"])
        if not getattr(compat, "_rdna3_sage_patched", False) and getattr(compat, "SAGE_ATTN_2_AVAILABLE", False):
            _sa2 = compat.sageattn_varlen
            _half = (torch.float16, torch.bfloat16)

            @torch._dynamo.disable
            def _fast_call_sage_attn_2_varlen(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs
            ):
                if torch.is_tensor(max_seqlen_q):
                    val = getattr(max_seqlen_q, "_rdna3_cached_int", None)
                    if val is None:
                        val = int(max_seqlen_q.item())
                        max_seqlen_q._rdna3_cached_int = val
                    max_seqlen_q = val
                if torch.is_tensor(max_seqlen_k):
                    val = getattr(max_seqlen_k, "_rdna3_cached_int", None)
                    if val is None:
                        val = int(max_seqlen_k.item())
                        max_seqlen_k._rdna3_cached_int = val
                    max_seqlen_k = val

                out_dtype = q.dtype
                if q.dtype not in _half:
                    q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
                elif not (q.dtype == k.dtype == v.dtype):
                    k, v = k.to(q.dtype), v.to(q.dtype)

                is_causal = kwargs.get("causal", False)
                sm_scale = 1.0 / math.sqrt(q.shape[-1])
                out = _sa2(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, is_causal, sm_scale)
                return out.to(out_dtype) if out.dtype != out_dtype else out

            compat.call_sage_attn_2_varlen = _fast_call_sage_attn_2_varlen
            for amod_name in attention_module_names:
                try:
                    amod = __import__(amod_name, fromlist=["call_sage_attn_2_varlen"])
                    amod.call_sage_attn_2_varlen = _fast_call_sage_attn_2_varlen
                except Exception:
                    pass
            compat._rdna3_sage_patched = True
            patched += 1
    except Exception:
        pass

    return patched


def _make_rdna3_conv3d_forward(mod: nn.Conv3d):
    ks = mod.kernel_size
    st = mod.stride
    pad = mod.padding
    dil = mod.dilation
    grp = mod.groups
    c_in = mod.in_channels
    c_out = mod.out_channels

    # Case A: 1x1x1 pointwise Conv3d -> rocBLAS GEMM (0 workspace)
    if ks == (1, 1, 1) and st == (1, 1, 1) and pad == (0, 0, 0) and grp == 1:
        def _conv_fwd_1x1(self, input, weight, bias):
            B, Ci, T, H, W = input.shape
            x_2d = input.permute(0, 2, 3, 4, 1).reshape(-1, Ci)
            w_2d = weight.view(c_out, Ci)
            if w_2d.dtype != x_2d.dtype:
                w_2d = w_2d.to(x_2d.dtype)
            b_use = bias.to(x_2d.dtype) if (bias is not None and bias.dtype != x_2d.dtype) else bias
            y = F.linear(x_2d, w_2d, b_use)
            return y.view(B, T, H, W, c_out).permute(0, 4, 1, 2, 3).contiguous()

        return _conv_fwd_1x1

    # Case B: Heavy (3,3,3) or (1,3,3), stride=1, pad=(0,1,1), C_in%16==0, C_out%64==0 -> Wave32 WMMA
    if (
        ks in ((3, 3, 3), (1, 3, 3))
        and st == (1, 1, 1)
        and pad == (0, 1, 1)
        and dil == (1, 1, 1)
        and grp == 1
        and (c_in % 16 == 0)
        and (c_out % 64 == 0)
    ):
        kt = ks[0]

        def _conv_fwd_wmma(self, input, weight, bias):
            if input.dtype != torch.bfloat16 or not input.is_cuda:
                return conv3d_2d_temporal_fallback(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)
            dev = input.device
            w_ptr = weight.data_ptr()
            cache = getattr(self, "_rdna3_wmma_cache", None)
            if cache is None or cache[0] != dev or cache[1] != w_ptr:
                w_p_full = pack_conv3d_3x3x3_c64(weight)
                w_p_sum = (
                    pack_conv3d_3x3x3_c64(weight.float().sum(dim=2, keepdim=True).to(torch.bfloat16))
                    if kt == 3
                    else w_p_full
                )
                b_f32 = bias.detach().float().contiguous() if bias is not None else None
                cache = (dev, w_ptr, w_p_full, w_p_sum, b_f32)
                self._rdna3_wmma_cache = cache
            _, _, w_p_full, w_p_sum, b_f32 = cache

            if kt == 3 and getattr(self, "_rdna3_t1_collapsed", False):
                return conv3d_3x3x3_wmma_bf16(input, w_p_sum, b_f32, c_out, kt=1)
            return conv3d_3x3x3_wmma_bf16(input, w_p_full, b_f32, c_out, kt=kt)

        return _conv_fwd_wmma

    # Case C: Small-channel or strided Conv3d -> exact 2D temporal unroll (zero 3D im2col / MIOpen NaN)
    def _conv_fwd_2d_unroll(self, input, weight, bias):
        return conv3d_2d_temporal_fallback(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    return _conv_fwd_2d_unroll


def _detach_oversized_memory_view(mod: nn.Module) -> None:
    """
    Break slice-view references on `InflatedCausalConv3d.memory` (upstream `input[:, :, mem_size:].detach()`)
    that otherwise pin multi-frame activation storages (~7.5 GB across 24 VAE layers on 1080p video).
    """
    mem = getattr(mod, "memory", None)
    if torch.is_tensor(mem) and mem.numel() > 0:
        needed_bytes = mem.numel() * mem.element_size()
        if mem.untyped_storage().nbytes() > needed_bytes:
            mod.memory = mem.detach().clone()


def patch_seedvr2_vae(
    vae: nn.Module,
    enforce_slicing: bool = True,
    disable_cudnn_on_rocm: bool = True,
) -> dict[str, int]:
    """
    Patch all `Conv3d` / `InflatedCausalConv3d` modules in SeedVR2's VAE to run on zero-MIOpen,
    zero-workspace RDNA3 Wave32 WMMA + 1x1 GEMM + 2D unroll, with automatic `T=1` collapse and
    `self.memory` view-leak protection.
    """
    if disable_cudnn_on_rocm and is_rocm_available():
        torch.backends.cudnn.enabled = False

    stats = {"wmma_3d": 0, "gemm_1x1": 0, "unroll_2d": 0, "memory_view_guard": 0}
    for m in vae.modules():
        if not isinstance(m, nn.Conv3d):
            continue
        if getattr(m, "_rdna3_vae_patched", False):
            continue

        ks, st, pad, dil, grp = m.kernel_size, m.stride, m.padding, m.dilation, m.groups
        c_in, c_out = m.in_channels, m.out_channels

        is_wmma_3d = (
            ks in ((3, 3, 3), (1, 3, 3))
            and st == (1, 1, 1)
            and pad == (0, 1, 1)
            and dil == (1, 1, 1)
            and grp == 1
            and (c_in % 16 == 0)
            and (c_out % 64 == 0)
        )
        if ks == (1, 1, 1) and st == (1, 1, 1) and pad == (0, 0, 0) and grp == 1:
            stats["gemm_1x1"] += 1
        elif is_wmma_3d:
            stats["wmma_3d"] += 1
        else:
            stats["unroll_2d"] += 1

        m._conv_forward = types.MethodType(_make_rdna3_conv3d_forward(m), m)

        # Wrap InflatedCausalConv3d forward for (a) T=1 algebraic collapse and (b) slice-view leak guard
        if type(m).__name__ == "InflatedCausalConv3d":
            orig_forward = m.forward
            can_t1_collapse = is_wmma_3d and ks == (3, 3, 3)

            def _guarded_causal_forward(
                self, input, memory_state=None, _orig=orig_forward, _t1_ok=can_t1_collapse
            ):
                if (
                    _t1_ok
                    and torch.is_tensor(input)
                    and input.size(2) == 1
                    and input.is_cuda
                    and input.dtype == torch.bfloat16
                    and memory_state is not None
                    and not _is_memory_state_named(memory_state, "ACTIVE")
                    and getattr(self, "temporal_padding", 0) == 1
                ):
                    self.memory = None
                    if (
                        not _is_memory_state_named(memory_state, "DISABLED")
                        and not self.training
                        and getattr(self, "memory_device", None) is not None
                    ):
                        mem = input.repeat(1, 1, 2, 1, 1).detach().clone()
                        self.memory = mem.to("cpu") if self.memory_device == "cpu" else mem
                    self._rdna3_t1_collapsed = True
                    try:
                        return self._conv_forward(input, self.weight, self.bias)
                    finally:
                        self._rdna3_t1_collapsed = False

                out = _orig(input, memory_state=memory_state) if memory_state is not None else _orig(input)
                _detach_oversized_memory_view(self)
                return out

            m.forward = types.MethodType(_guarded_causal_forward, m)
            stats["memory_view_guard"] += 1

        orig_apply = m._apply

        def _clear_cache_apply(self, fn, _orig_apply=orig_apply):
            self._rdna3_wmma_cache = None
            return _orig_apply(fn)

        m._apply = types.MethodType(_clear_cache_apply, m)
        m._rdna3_vae_patched = True

    if enforce_slicing:
        if hasattr(vae, "use_slicing"):
            vae.use_slicing = True
        if hasattr(vae, "slicing_latent_min_size"):
            vae.slicing_latent_min_size = min(int(vae.slicing_latent_min_size), 1)
        if hasattr(vae, "slicing_sample_min_size"):
            vae.slicing_sample_min_size = min(int(vae.slicing_sample_min_size), 4)

    return stats


def patch_seedvr2_dit(
    dit: nn.Module,
    convert_fp16_to_bf16: bool = True,
    mlp_chunk_size: int = 4096,
) -> dict[str, int]:
    """
    Patch SeedVR2 DiT (3B FP16/BF16 and 7B FP8/mixed) with fused RDNA3 kernels:
      - One-shot FP16 -> BF16 conversion (keeps FP8 weights in FP8).
      - Strided Wave32 RMSNorm (D=128) & fast LayerNorm.
      - In-place 3D RoPE (`NaMMRotaryEmbedding3d` & `NaRotaryEmbedding3d`) with cached cos/sin.
      - `AdaSingle` `B=1` zero-copy broadcasting & exact `emb.view(B, dim, -1, 3)` layout.
      - Constant-LUT FP8-e4m3fn -> BF16 Linear layers & token-chunked MLP / SwiGLUMLP.
    """
    actual = dit.dit_model if hasattr(dit, "dit_model") else dit
    stats = {
        "fp16_to_bf16": 0,
        "rmsnorm": 0,
        "layernorm": 0,
        "rope": 0,
        "ada": 0,
        "fp8_linear": 0,
        "mlp_chunked": 0,
    }

    if convert_fp16_to_bf16:
        for p in actual.parameters():
            if p.dtype == torch.float16:
                p.data = p.data.to(torch.bfloat16)
                stats["fp16_to_bf16"] += 1
        for b in actual.buffers():
            if b.dtype == torch.float16:
                b.data = b.data.to(torch.bfloat16)
                stats["fp16_to_bf16"] += 1
        if hasattr(dit, "is_fp16_model") and dit.is_fp16_model and stats["fp16_to_bf16"] > 0:
            dit.model_dtype = torch.bfloat16
            dit.is_fp16_model = False

    for m in actual.modules():
        cn = type(m).__name__
        if getattr(m, "_rdna3_dit_patched", False):
            continue

        if cn == "CustomRMSNorm":
            def _fast_rmsnorm(self, input):
                if (
                    input.is_cuda
                    and input.dtype == torch.bfloat16
                    and input.ndim == 3
                    and input.shape[2] == 128
                    and input.stride(2) == 1
                    and len(self.normalized_shape) == 1
                    and self.normalized_shape[0] == 128
                ):
                    w = None
                    if self.elementwise_affine and self.weight is not None:
                        w = self.weight
                        if w.dtype != torch.bfloat16:
                            w = fp8_e4m3fn_to_bf16(w) if w.dtype == torch.float8_e4m3fn else w.to(torch.bfloat16)
                    return rmsnorm_d128_bf16(input, w, self.eps)
                w = None
                if self.elementwise_affine and self.weight is not None:
                    w = self.weight if self.weight.dtype == input.dtype else self.weight.to(input.dtype)
                return F.rms_norm(input, self.normalized_shape, w, self.eps)

            m.forward = types.MethodType(_fast_rmsnorm, m)
            m._rdna3_dit_patched = True
            stats["rmsnorm"] += 1

        elif cn == "CustomLayerNorm":
            def _fast_ln(self, input):
                if not self.elementwise_affine or self.weight is None:
                    return F.layer_norm(input, self.normalized_shape, None, None, self.eps)
                w = self.weight if self.weight.dtype == input.dtype else self.weight.to(input.dtype)
                b = None if self.bias is None else (self.bias if self.bias.dtype == input.dtype else self.bias.to(input.dtype))
                return F.layer_norm(input, self.normalized_shape, w, b, self.eps)

            m.forward = types.MethodType(_fast_ln, m)
            m._rdna3_dit_patched = True
            stats["layernorm"] += 1

        elif cn == "NaMMRotaryEmbedding3d":
            def _fast_mmrope3d(self, vid_q, vid_k, vid_shape, txt_q, txt_k, txt_shape, cache):
                vc, vs, tc, ts = cache(
                    "rdna3_mmrope_cossin_3d",
                    lambda: self._rdna3_build_cossin(vid_shape, txt_shape, vid_q.device),
                )
                if vc.device != vid_q.device:
                    vc, vs, tc, ts = vc.to(vid_q.device), vs.to(vid_q.device), tc.to(vid_q.device), ts.to(vid_q.device)
                if vid_q.is_cuda and vid_q.dtype == torch.bfloat16 and vid_q.is_contiguous() and vid_k.is_contiguous() and vid_q.shape[-1] <= 128:
                    rope_qk_inplace_bf16(vid_q, vid_k, vc, vs)
                    rope_qk_inplace_bf16(txt_q, txt_k, tc, ts)
                    return vid_q, vid_k, txt_q, txt_k
                return type(self).forward(self, vid_q, vid_k, vid_shape, txt_q, txt_k, txt_shape, cache)

            def _build_mm_cossin(self, vid_shape, txt_shape, device):
                with torch.autocast(device_type="cuda", enabled=False):
                    vf, tf = self.get_freqs(vid_shape, txt_shape)
                    vf = vf.to(device=device, dtype=torch.float32)
                    tf = tf.to(device=device, dtype=torch.float32)
                    return (
                        torch.cos(vf).contiguous(),
                        torch.sin(vf).contiguous(),
                        torch.cos(tf).contiguous(),
                        torch.sin(tf).contiguous(),
                    )

            m._rdna3_build_cossin = types.MethodType(_build_mm_cossin, m)
            m.forward = types.MethodType(_fast_mmrope3d, m)
            m._rdna3_dit_patched = True
            stats["rope"] += 1

        elif cn == "NaRotaryEmbedding3d":
            def _fast_narope3d(self, q, k, shape, cache):
                c, s = cache(
                    "rdna3_narope_cossin_3d",
                    lambda: self._rdna3_build_cossin(shape, q.device),
                )
                if c.device != q.device:
                    c, s = c.to(q.device), s.to(q.device)
                if q.is_cuda and q.dtype == torch.bfloat16 and q.is_contiguous() and k.is_contiguous() and q.shape[-1] <= 128:
                    rope_qk_inplace_bf16(q, k, c, s)
                    return q, k
                return type(self).forward(self, q, k, shape, cache)

            def _build_na_cossin(self, shape, device):
                with torch.autocast(device_type="cuda", enabled=False):
                    f = self.get_freqs(shape).to(device=device, dtype=torch.float32)
                    return torch.cos(f).contiguous(), torch.sin(f).contiguous()

            m._rdna3_build_cossin = types.MethodType(_build_na_cossin, m)
            m.forward = types.MethodType(_fast_narope3d, m)
            m._rdna3_dit_patched = True
            stats["rope"] += 1

        elif cn == "AdaSingle":
            m._rdna3_layer_map = {name: i for i, name in enumerate(m.layers)}

            def _fast_ada(self, hid, emb, layer, mode, cache=None, branch_tag="", hid_len=None):
                idx = self._rdna3_layer_map[layer]
                B = emb.shape[0]
                # Use (B, dim, -1, 3) to handle single-layer AdaSingle receiving 6*dim shared embeddings
                emb_l = emb.view(B, self.dim, -1, 3)[:, :, idx, :]
                if hid.ndim > 2:
                    emb_l = emb_l.view((B,) + (1,) * (hid.ndim - 2) + (emb_l.shape[1], 3))

                if hid_len is not None and B > 1:
                    if cache is not None:
                        emb_l = cache(
                            f"rdna3_emb_rep_{idx}_{branch_tag}",
                            lambda: torch.repeat_interleave(emb_l, hid_len, dim=0),
                        )
                    else:
                        emb_l = torch.repeat_interleave(emb_l, hid_len, dim=0)

                shiftA, scaleA, gateA = emb_l.unbind(-1)
                dt = hid.dtype
                if mode == "in":
                    shiftB = getattr(self, f"{layer}_shift", None)
                    scaleB = getattr(self, f"{layer}_scale", None)
                    if shiftB is not None and shiftB.dtype != dt:
                        shiftB = shiftB.to(dt)
                    if scaleB is not None and scaleB.dtype != dt:
                        scaleB = scaleB.to(dt)
                    scale = (scaleA + scaleB) if scaleB is not None else scaleA
                    shift = (shiftA + shiftB) if shiftB is not None else shiftA
                    return hid.mul_(scale).add_(shift)
                elif mode == "out":
                    gateB = getattr(self, f"{layer}_gate", None)
                    if gateB is not None:
                        if gateB.dtype != dt:
                            gateB = gateB.to(dt)
                        return hid.mul_(gateA + gateB)
                    return hid.mul_(gateA)
                raise NotImplementedError(f"Unsupported AdaSingle mode: {mode}")

            m.forward = types.MethodType(_fast_ada, m)
            m._rdna3_dit_patched = True
            stats["ada"] += 1

        elif isinstance(m, nn.Linear) and m.weight is not None and m.weight.dtype == torch.float8_e4m3fn:
            def _fast_fp8_linear(self, input):
                w_bf16 = fp8_e4m3fn_to_bf16(self.weight)
                b = self.bias
                if b is not None and b.dtype != input.dtype:
                    b = fp8_e4m3fn_to_bf16(b) if b.dtype == torch.float8_e4m3fn else b.to(input.dtype)
                x = input if input.dtype == torch.bfloat16 else input.to(torch.bfloat16)
                out = F.linear(x, w_bf16, b)
                return out if out.dtype == input.dtype else out.to(input.dtype)

            m.forward = types.MethodType(_fast_fp8_linear, m)
            m._rdna3_dit_patched = True
            stats["fp8_linear"] += 1

        elif cn == "MLP" and hasattr(m, "proj_in") and hasattr(m, "proj_out") and hasattr(m, "act"):
            step = int(mlp_chunk_size)

            def _chunked_mlp(self, x, _step=step):
                if x.ndim == 2 and x.shape[0] > _step and x.is_cuda:
                    w1 = self.proj_in.weight
                    w1 = fp8_e4m3fn_to_bf16(w1) if w1.dtype == torch.float8_e4m3fn else (w1 if w1.dtype == x.dtype else w1.to(x.dtype))
                    b1 = self.proj_in.bias
                    if b1 is not None and b1.dtype != x.dtype:
                        b1 = fp8_e4m3fn_to_bf16(b1) if b1.dtype == torch.float8_e4m3fn else b1.to(x.dtype)

                    w2 = self.proj_out.weight
                    w2 = fp8_e4m3fn_to_bf16(w2) if w2.dtype == torch.float8_e4m3fn else (w2 if w2.dtype == x.dtype else w2.to(x.dtype))
                    b2 = self.proj_out.bias
                    if b2 is not None and b2.dtype != x.dtype:
                        b2 = fp8_e4m3fn_to_bf16(b2) if b2.dtype == torch.float8_e4m3fn else b2.to(x.dtype)

                    out = torch.empty_like(x)
                    N = x.shape[0]
                    for i in range(0, N, _step):
                        j = min(N, i + _step)
                        out[i:j] = F.linear(self.act(F.linear(x[i:j], w1, b1)), w2, b2)
                    return out
                return self.proj_out(self.act(self.proj_in(x)))

            m.forward = types.MethodType(_chunked_mlp, m)
            m._rdna3_dit_patched = True
            stats["mlp_chunked"] += 1

        elif cn == "SwiGLUMLP" and hasattr(m, "proj_in_gate") and hasattr(m, "proj_in") and hasattr(m, "proj_out"):
            step = int(mlp_chunk_size)

            def _chunked_swiglu(self, x, _step=step):
                if x.ndim == 2 and x.shape[0] > _step and x.is_cuda:
                    out = torch.empty_like(x)
                    N = x.shape[0]
                    for i in range(0, N, _step):
                        j = min(N, i + _step)
                        xc = x[i:j]
                        out[i:j] = self.proj_out(F.silu(self.proj_in_gate(xc)) * self.proj_in(xc))
                    return out
                return self.proj_out(F.silu(self.proj_in_gate(x)) * self.proj_in(x))

            m.forward = types.MethodType(_chunked_swiglu, m)
            m._rdna3_dit_patched = True
            stats["mlp_chunked"] += 1

    return stats


def enable_seedvr2_rdna3_ops(
    dit: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    patch_na: bool = True,
    convert_fp16_to_bf16: bool = True,
    enforce_vae_slicing: bool = True,
) -> dict[str, object]:
    """One-call convenience helper to apply all RDNA3 SeedVR2 optimizations."""
    report: dict[str, object] = {}
    if patch_na:
        report["na_patched"] = patch_seedvr2_na()
    if vae is not None:
        report["vae"] = patch_seedvr2_vae(vae, enforce_slicing=enforce_vae_slicing)
    if dit is not None:
        report["dit"] = patch_seedvr2_dit(dit, convert_fp16_to_bf16=convert_fp16_to_bf16)
    return report
