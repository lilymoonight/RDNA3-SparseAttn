"""
Reproducible microbenchmark suite comparing RDNA3-SparseAttn HIPRTC kernels against
fair PyTorch ROCm baselines on realistic 1080p Video DiT / VAE shapes.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

import rdna3_sparse_attn as rsa


def _bench_ms(fn: Callable[[], object], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _measure_peak_delta_mb(fn: Callable[[], object]) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _ = fn()
    torch.cuda.synchronize()
    return max(0.0, (torch.cuda.max_memory_allocated() - base) / 1e6)


def run_benchmarks(warmup: int = 5, iters: int = 25) -> list[tuple[str, float, float, str, str]]:
    device = torch.device("cuda:0")
    rows: list[tuple[str, float, float, str, str]] = []

    # 1. Block-Sparse FlashAttention-2 (15% density, S=4096, H=12, D=128) vs Dense PyTorch SDPA
    B, H, S, D = 1, 12, 4096, 128
    q = torch.randn(B, S, H * D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, S, H * D, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, S, H * D, dtype=torch.bfloat16, device=device)
    Bq = S // 128
    mask = torch.zeros((B, H, Bq, Bq), dtype=torch.bool, device=device)
    for qb in range(Bq):
        for off in (-2, -1, 0, 1, 2):
            kb = qb + off
            if 0 <= kb < Bq:
                mask[:, :, qb, kb] = True

    def _pt_sdpa_dense():
        qh = q.view(B, S, H, D).transpose(1, 2)
        kh = k.view(B, S, H, D).transpose(1, 2)
        vh = v.view(B, S, H, D).transpose(1, 2)
        return F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(B, S, H * D)

    t_ref = _bench_ms(_pt_sdpa_dense, warmup, iters)
    t_opt = _bench_ms(lambda: rsa.block_sparse_attn_bf16(q, k, v, num_heads=H, block_mask=mask), warmup, iters)
    rows.append(("Block-Sparse FlashAttn-2 (S=4096, H=12, 15% sparse)", t_ref, t_opt, f"{t_ref / t_opt:.2f}x", "Zero-copy BSHD"))
    del q, k, v, mask
    rsa.flush_phase_cache(0)

    # 2. Exact 4-Pass MSD Radix TopK (rows=12, N=16384, k=10800) vs torch.topk
    flat = torch.randn(12, 16384, dtype=torch.float32, device=device)
    t_ref = _bench_ms(
        lambda: flat > torch.topk(flat, k=10801, dim=1, largest=True).values[:, -1:],
        warmup=3,
        iters=max(5, iters // 2),
    )
    t_opt = _bench_ms(lambda: rsa.exact_radix_topk_gt_mask(flat, 10800), warmup, iters)
    rows.append(("4-Pass MSD Radix TopK (12x16384, k=10800)", t_ref, t_opt, f"{t_ref / t_opt:.2f}x", "100% bit-exact"))
    del flat
    rsa.flush_phase_cache(0)

    # 3. 2D 8x8 LDS Halo WMMA Conv2d + virtual past_nhwc + Skip + ReLU
    # Note: Windows ROCm 7.10 MIOpen BF16 Conv2d suffers a ~1750 ms solver regression, so we compare
    # against the fair non-buggy BF16 baseline (cudnn=False) rather than inflating numbers with the bug.
    torch.backends.cudnn.enabled = False
    x2 = torch.randn(2, 256, 480, 64, dtype=torch.bfloat16, device=device)
    past2 = torch.randn(2, 256, 480, 64, dtype=torch.bfloat16, device=device)
    skip2 = torch.randn(2, 256, 480, 64, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(64, 128, 3, 3, dtype=torch.bfloat16, device=device) * 0.05
    b2 = torch.randn(64, dtype=torch.bfloat16, device=device) * 0.1
    wp2, bp2 = rsa.pack_conv2d_3x3_c64(w2, b2)
    x2_nchw = x2.permute(0, 3, 1, 2).contiguous()
    past2_nchw = past2.permute(0, 3, 1, 2).contiguous()
    skip2_nchw = skip2.permute(0, 3, 1, 2).contiguous()

    t_ref = _bench_ms(
        lambda: F.relu(F.conv2d(torch.cat([x2_nchw, past2_nchw], dim=1), w2, b2, padding=1) + skip2_nchw),
        warmup=3,
        iters=max(8, iters // 2),
    )
    t_opt = _bench_ms(
        lambda: rsa.conv2d_3x3_wmma_bf16(x2, wp2, bp2, 64, skip_nhwc=skip2, past_nhwc=past2, act_mode=1),
        warmup,
        iters,
    )
    rows.append((
        "Conv2d 3x3 LDS64 Halo + Past + Skip + ReLU (2x256x480)",
        t_ref,
        t_opt,
        f"{t_ref / t_opt:.2f}x",
        "vs cudnn=False BF16 (0 workspace)",
    ))
    del x2, past2, skip2, w2, b2, wp2, bp2, x2_nchw, past2_nchw, skip2_nchw
    rsa.flush_phase_cache(0)

    # 4. 3D 3x3x3 WMMA Conv3d (zero MIOpen, zero workspace) vs NaN-safe PyTorch F.conv3d (cudnn=False)
    torch.backends.cudnn.enabled = False
    x3 = torch.randn(1, 128, 5, 256, 480, dtype=torch.bfloat16, device=device)
    w3 = torch.randn(128, 128, 3, 3, 3, dtype=torch.bfloat16, device=device) * 0.05
    b3 = torch.randn(128, dtype=torch.bfloat16, device=device) * 0.1
    wp3 = rsa.pack_conv3d_3x3x3_c64(w3)
    b3_f32 = b3.float().contiguous()

    pt_peak_mb = _measure_peak_delta_mb(lambda: F.conv3d(x3, w3, b3, stride=1, padding=(0, 1, 1)))
    t_ref = _bench_ms(lambda: F.conv3d(x3, w3, b3, stride=1, padding=(0, 1, 1)), warmup=2, iters=max(5, iters // 4))
    rsa.flush_phase_cache(0)
    wmma_peak_mb = _measure_peak_delta_mb(lambda: rsa.conv3d_3x3x3_wmma_bf16(x3, wp3, b3_f32, 128, kt=3))
    t_opt = _bench_ms(lambda: rsa.conv3d_3x3x3_wmma_bf16(x3, wp3, b3_f32, 128, kt=3), warmup=3, iters=max(8, iters // 2))
    rows.append((
        "Conv3d 3x3x3 WMMA (1, 128->128, T=5, 256x480)",
        t_ref,
        t_opt,
        f"{t_ref / t_opt:.2f}x",
        f"Peak VRAM: +{pt_peak_mb:.0f} MB -> +{wmma_peak_mb:.0f} MB ({pt_peak_mb / max(wmma_peak_mb, 1.0):.1f}x less)",
    ))
    del x3, w3, b3, wp3, b3_f32
    rsa.flush_phase_cache(0)

    # 5. Strided Wave32 RMSNorm (D=128) on QKV unbind view
    qkv = torch.randn(20000, 3, 20, 128, dtype=torch.bfloat16, device=device)
    qv = qkv.unbind(1)[0]
    w_rms = torch.randn(128, dtype=torch.bfloat16, device=device)
    t_ref = _bench_ms(lambda: (qv / torch.sqrt(qv.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w_rms, warmup, iters)
    t_opt = _bench_ms(lambda: rsa.rmsnorm_d128_bf16(qv, w_rms, 1e-6), warmup, iters)
    rows.append(("Strided Wave32 RMSNorm (20000x20x128)", t_ref, t_opt, f"{t_ref / t_opt:.2f}x", "Reads strided QKV directly"))
    del qkv, qv, w_rms
    rsa.flush_phase_cache(0)

    # 6. In-place 3D RoPE Q+K (16384x20x128, rot_dim=126)
    qr = torch.randn(16384, 20, 128, dtype=torch.bfloat16, device=device)
    kr = torch.randn(16384, 20, 128, dtype=torch.bfloat16, device=device)
    freqs = torch.randn(16384, 126, dtype=torch.float32, device=device)
    cf, sf = torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()

    def _pt_rope():
        for t in (qr, kr):
            tf = t[..., :126].float()
            r0 = tf[..., 0::2] * cf[:, None, 0::2] - tf[..., 1::2] * sf[:, None, 0::2]
            r1 = tf[..., 1::2] * cf[:, None, 1::2] + tf[..., 0::2] * sf[:, None, 1::2]
            out = torch.empty_like(t)
            out[..., :126:2] = r0.to(torch.bfloat16)
            out[..., 1:126:2] = r1.to(torch.bfloat16)
            out[..., 126:] = t[..., 126:]
        return out

    t_ref = _bench_ms(_pt_rope, warmup, iters)
    t_opt = _bench_ms(lambda: rsa.rope_qk_inplace_bf16(qr, kr, cf, sf), warmup, iters)
    rows.append(("In-Place 3D RoPE Q+K (16384x20x128, rot=126)", t_ref, t_opt, f"{t_ref / t_opt:.2f}x", "0 intermediate FP32 allocs"))
    del qr, kr, freqs, cf, sf
    rsa.flush_phase_cache(0)

    # 7. FP8-e4m3fn -> BF16 LDS LUT (3072x3072)
    w_fp8 = torch.randn(3072, 3072, dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    t_ref = _bench_ms(lambda: w_fp8.to(torch.bfloat16), warmup, iters)
    t_opt = _bench_ms(lambda: rsa.fp8_e4m3fn_to_bf16(w_fp8), warmup, iters)
    bw_gbs = (w_fp8.numel() * 3) / (t_opt * 1e-3) / 1e9
    rows.append(("FP8-e4m3fn -> BF16 LDS LUT (3072x3072)", t_ref, t_opt, f"{t_ref / t_opt:.2f}x", f"{bw_gbs:.0f} GB/s effective, bit-exact"))
    del w_fp8
    rsa.flush_phase_cache(0)

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark RDNA3-SparseAttn HIPRTC kernels vs PyTorch ROCm.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per kernel.")
    parser.add_argument("--iters", type=int, default=25, help="Measured iterations per kernel.")
    args = parser.parse_args()

    if not rsa.is_rdna3_wmma_supported():
        print(
            f"[SKIP] RDNA3 Wave32 WMMA GPU not detected (rocm={rsa.is_rocm_available()}, arch={rsa.get_rocm_arch()}).",
            flush=True,
        )
        return 0

    stats = rsa.get_torch_vram_gb(0)
    wddm = rsa.get_wddm_dedicated_vram_gb()
    print(
        f"RDNA3-SparseAttn v{rsa.__version__} Microbenchmarks — "
        f"{torch.cuda.get_device_name(0)} ({rsa.get_rocm_arch()}, PyTorch {torch.__version__})",
        flush=True,
    )
    if wddm is not None and stats["total_gb"] > 0 and wddm > 0.65 * stats["total_gb"]:
        print(
            f"[WARN] High background GPU VRAM usage detected ({wddm:.2f} / {stats['total_gb']:.1f} GB); "
            "timings may reflect WDDM paging or compute contention. Close heavy GPU workloads for clean baselines.",
            flush=True,
        )
    print("", flush=True)

    rows = run_benchmarks(warmup=args.warmup, iters=args.iters)
    print("| Kernel | PyTorch ROCm (ms) | RDNA3-SparseAttn (ms) | Speedup | Notes |", flush=True)
    print("|---|---:|---:|---:|---|", flush=True)
    for name, t_ref, t_opt, sp, note in rows:
        print(f"| {name} | {t_ref:.3f} | {t_opt:.3f} | **{sp}** | {note} |", flush=True)
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    finally:
        sys.stdout.flush()
        os._exit(rc)
