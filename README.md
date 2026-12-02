# RDNA3-SparseAttn

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch ROCm](https://img.shields.io/badge/PyTorch-ROCm%20%28Windows%20%26%20Linux%29-EE4C2C.svg)](pyproject.toml)

**Zero-build AMD RDNA3 (`gfx1100–gfx1103`) Wave32 WMMA Block-Sparse FlashAttention-2, zero-MIOpen 2D/3D WMMA Convolutions, fused Video DiT primitives, and Windows 11 WDDM VRAM guards.**

> **No WSL2. No Triton. No MSVC. No external ROCm SDK toolchain.**  
> Kernels compile directly at first use (~0.4 s) through the `hiprtc` runtime bundled inside PyTorch ROCm wheels and cache `.hsaco` binaries locally. Only dependency: `torch >= 2.4.0`.

---

## Why RDNA3-SparseAttn?

Running modern Video DiT Super-Resolution models (**FlashVSR / FlashVSR+**, **SeedVR2-3B / 7B FP8**) on consumer AMD RDNA3 GPUs — especially on **native Windows 11 ROCm** — normally hits five severe walls:

1. **No CUDA `block_sparse_attn` kernel** → falling back to dense SDPA or tile workarounds slows FlashVSR by an order of magnitude (~0.96 FPS tiled on 7900 XT).
2. **PyTorch ROCm `torch.topk` / `torch.argsort` stalls** → `torch.topk` on large block-score tables and `torch.argsort` in window indexing waste hundreds of milliseconds per call.
3. **Windows ROCm MIOpen `Conv3d` NaN corruption & multi-GB `im2col` workspaces** → disabling cuDNN/MIOpen avoids NaN rainbow bands, but native fallback allocates multi-GB workspaces that trigger silent **Windows 11 WDDM PCIe paging** (~16.5–16.8 GB cliff on 20 GB cards, causing 20×–100× slowdowns or full desktop freezes).
4. **Hidden tensor slice-view leaks** → uncloned streaming KV caches (`k[-keep:]`) and causal VAE memory views (`input[:, :, -2:].detach()`) pin multi-gigabyte historical frames in VRAM.
5. **Unfused BF16 normalization, 3D RoPE, and FP8 dequantization overhead** → dozens of extra full-tensor HBM round-trips per DiT block.

**RDNA3-SparseAttn** replaces those bottlenecks with deterministic BF16 (FP32-accumulator) Wave32 WMMA HIPRTC kernels and clean, decoupled runtime adapters — with zero vendored third-party code.

---

## Measured End-to-End Results (AMD Radeon RX 7900 XT 20 GB, Native Windows 11 ROCm)

All throughput numbers below are measured on an idle **RX 7900 XT (20 GB, `gfx1100`)** running **native Windows 11 + PyTorch ROCm** (0 NaNs, no WSL2) and normalized to **Output Megapixels per Second (`MP/s`)** at exact model compute resolution so cross-resolution comparisons are transparent:

| Workload | Exact Compute Resolution (`MP/frame`) | Same-GPU Baseline (Stock PyTorch ROCm) | With `RDNA3-SparseAttn` | True Output-Pixel Speedup & Peak VRAM |
|---|---|---:|---:|---|
| **FlashVSR v1.1** (`sr=2.0, kv=2.0`, untiled) | `1920×1024` (`1.966 MP`, 128-aligned 1080p) | Untiled: **OOM (`47.46 GiB` mask)**; Tiled `512×512` (15 tiles, `ov=64`, compute-only): `0.96 FPS` (**`1.88 MP/s`**) | **`2.15 FPS`** (**`4.24 MP/s`**) | **`2.25×` vs same-GPU tiled** *(untiled, zero seams, `6.61 GB` peak)* |
| **FlashVSR v1.1** (`sr=1.5, kv=3.0`, untiled) | `1920×1024` (`1.966 MP`, 128-aligned 1080p) | Same tiled baseline: `0.96 FPS` (**`1.88 MP/s`**) | **`2.23 FPS`** (**`4.39 MP/s`**) | **`2.33×` vs same-GPU tiled** *(`6.61 GB` peak; `2.58 FPS / 4.44 MP/s` on cropped `1920×896`)* |
| **SeedVR2-3B** (still photo) | `1688×3000` (`5.064 MP`) | `64.01 s` total (`26.56 s` VAE, `13.89 GB` peak) | **`22.16 s`** total (`10.74 s` compute; **`3.56 s` VAE**) | **VAE `7.46×`**, `13.89 → 2.94 GB` peak (`PSNR 52.43 dB` vs PyTorch) |
| **SeedVR2-7B Sharp FP8** (still photo, 0 BlockSwap) | `2048×3640` (`7.455 MP`) | `134.64 s` total (`100.79 s` DiT) | **`35.73 s`** total (**`12.23 s` DiT**) | **DiT `8.24×`** (`PSNR 45.87 dB` vs upstream SDPA) |
| **SeedVR2-3B** (17-frame video) | `1920×1080` (`2.074 MP`), 17 frames | `332.5 s` VAE decode *(7.5 GB view leak)* | **`0.268 FPS`** (**`0.56 MP/s`**; `7.45 s` DiT, **`39.71 s` VAE**) | **DiT `3.31×` / VAE `8.37×`**, `9.76 GB` peak |
| **SeedVR2-7B Sharp FP8** (17-frame video, `swap=4`) | `1920×1080` (`2.074 MP`), 17 frames | WDDM thrash / OOM | **`0.225 FPS`** (**`0.47 MP/s`**; `19.32 s` DiT, `40.22 s` VAE) | Stable `11.15 GB` peak (4096-token chunked MLP + 3D WMMA) |

> *Cross-repo context (`caokou/ComfyUI-FlashVSR-SeedVR2-AMD-ROCm`, Ubuntu RX 7900 XT):* reports `~0.96 FPS` end-to-end (incl. ComfyUI & encode overhead) on `544→1088 ×2` (`Tiny Fast`, `sr=2.0, kv=2.0`, `tile=256/ov=32`, **9 spatial tiles = 3×3**). Although the second input dimension is unpublished, `3×3` tiling at stride `224` bounds both input sides to `[481, 704]` → output `1088×[962..1408]` (`1.05–1.53 MP/frame`, i.e. `~1.01–1.47 MP/s`). Compared against our pure-compute `4.24 MP/s` at identical `sr=2.0, kv=2.0`, untiled `RDNA3-SparseAttn` delivers **`~2.9×–4.2×` higher output pixel throughput** (and **`2.25×`** against our strict same-machine, same-`1920×1024`, compute-only tiled PyTorch baseline).

---

## Single-Kernel Microbenchmarks (Idle RX 7900 XT `gfx1100`, Native Windows 11 ROCm)

Measured via `python benchmarks/bench_rdna3_kernels.py --warmup 5 --iters 25` on an idle **AMD Radeon RX 7900 XT (`gfx1100`, `PyTorch 2.10.0a0+rocm7.10`)**:

| Kernel | PyTorch ROCm (ms) | `RDNA3-SparseAttn` (ms) | Speedup | Notes |
|---|---:|---:|---:|---|
| **Block-Sparse FlashAttn-2** (`S=4096, H=12, 15% sparse`) vs Dense SDPA | `3.453` | **`0.625`** | **5.52×** | Zero-copy BSHD |
| **4-Pass MSD Radix TopK** (`12×16384, k=10800`) vs `torch.topk` | `0.429` | **`0.115`** | **3.73×** | 100% bit-exact |
| **Conv2d 3×3 LDS64 Halo + Past + Skip + ReLU** (`2×256×480, 128→64`) | `3.126` | **`0.604`** | **5.17×** | Fair `cudnn=False` BF16 baseline (0 workspace)* |
| **Conv3d 3×3×3 WMMA** (`1, 128→128, T=5, 256×480`) vs NaN-safe `F.conv3d` | `12.556` | **`6.936`** | **1.81×** | Peak VRAM: `+2642 MB → +252 MB` (**10.5× less**) |
| **Strided Wave32 RMSNorm** (`20000×20×128`) vs Unfused PyTorch | `1.165` | **`0.329`** | **3.54×** | Reads strided QKV `unbind` views directly |
| **In-Place 3D RoPE Q+K** (`16384×20×128, rot=126`) vs PyTorch | `7.346` | **`2.070`** | **3.55×** | 0 intermediate FP32 allocations |
| **FP8-e4m3fn → BF16 LDS LUT** (`3072×3072`) vs `.to(bfloat16)` | `0.087` | **`0.061`** | **1.42×** | `463 GB/s` effective, 100% bit-exact |

> *\*Fair-baseline note:* On Windows ROCm 7.10, default MIOpen BF16 `F.conv2d` (`cudnn=True`) hits a severe `~1758 ms` solver regression on this shape (while MIOpen FP16 runs in `0.912 ms` alone + `283 MB` workspace). The table intentionally compares against the non-broken `cudnn=False` BF16 baseline (`3.126 ms`) rather than inflating speedups with the MIOpen BF16 bug.

---

## Verified Numerical Parity (`tests/test_parity.py` on RX 7900 XT `gfx1100`)

Every kernel uses deterministic BF16 inputs with **FP32 accumulation** (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) and is verified against exact PyTorch FP32/BF16 references:

| Kernel / Operator | Test Shape | Verified Parity |
|---|---|---|
| `block_sparse_attn_bf16` (BSHD & BHSD, 128×128 mask) | `(1, 512×512, H=12)` & `(2, 530×790, H=6)` | `cos = 0.999998`, `0 NaN` (incl. all-masked rows) |
| `dense_flash_attn_bf16` (BSHD Cross-Attention) | `(1, 512×512, H=12)` & `(2, 530×790, H=6)` | `cos = 0.999997 – 0.999998` |
| `exact_radix_topk_gt_mask` (4-Pass 256-Bin IEEE-754 MSD) | `(12, 16384)` incl. ties & `±0.0` | **100% bit-exact** (`torch.equal`) |
| `conv2d_3x3_wmma_bf16` (2D 8×8 / 10×10 LDS Halo + Past + Skip + ReLU) | `(2, 67×71, 128→128)` replicate pad | `cos = 0.999996` |
| `conv2d_3x3_wmma_bf16` (1D 64-pix + SiLU + NCHW) | `(2, 37×41, 16→48)` | `cos = 0.999995` |
| `conv3d_3x3x3_wmma_bf16` (Single-pass & Temporal Micro-Chunk) | `T=1 kt=1 (256→256)` & `T=7 kt=3 (128→128)` | `cos = 1.000000` |
| `rmsnorm_d128_bf16` (Strided QKV unbind view) | `(8192, 12, 128)` | `cos = 1.000000` |
| `rmsnorm_act_bf16` (`C ∈ {1536, 2048, 3072}` + SiLU) | `(256, C)` | `cos > 0.9998` |
| `layernorm_1536_bf16` | `(512, 1536)` | `cos = 1.000000` |
| `rope_qk_inplace_bf16` (Interleaved 3D RoPE, partial `rot_dim`) | `(2048, 16, 128)`, `rot_dim ∈ {126, 128}` | `cos > 0.9999`, exact unrotated tail |
| `fp8_e4m3fn_to_bf16` (256-entry LDS LUT) | All 256 codepoints + `(3072, 3072)` | **100% bit-exact** (`uint16` view) |
| `fused_qkv_rmsnorm_rope_winpart_1536` + `fused_winrev_1536` | `(1, 2×16×16, 4608)` | `cos_q = 0.999966`, `cos_k = 0.999974`, exact V roundtrip |
| `gather_3x3_replicate_nhwc_bf16` | `(8, 15, 23, 64)` | **100% bit-exact** |

---

## Hardware & OS Compatibility

| Hardware / Architecture | OS | Status | Execution Path |
|---|---|---|---|
| **RX 7900 XT / XTX / GRE (`gfx1100`)** | Windows 11 & Linux ROCm | **Tested & Verified** | Native RDNA3 Wave32 WMMA HIPRTC kernels |
| **RX 7800 XT / 7700 XT (`gfx1101`)** | Windows 11 & Linux ROCm | Same RDNA3 WMMA ISA *(community testing welcome)* | Native RDNA3 Wave32 WMMA HIPRTC kernels |
| **RX 7600 / 7600 XT (`gfx1102`) & Phoenix/Hawk Point (`gfx1103`)** | Windows 11 & Linux ROCm | Same RDNA3 WMMA ISA *(community testing welcome)* | Native RDNA3 Wave32 WMMA HIPRTC kernels |
| Other GPUs (RDNA2, CDNA, NVIDIA) / CPU | Windows / Linux / macOS | Supported via fallback | Automatic exact PyTorch SDPA / Conv / Norm fallback |

> Override target architecture manually if needed via `RDNA3_SPARSE_ATTN_FORCE_ARCH=gfx1100`, or customize `.hsaco` cache location via `RDNA3_SPARSE_ATTN_CACHE_DIR`.

---

## Installation

Install directly from GitHub via `pip` (zero build toolchain required):

```bash
pip install git+https://github.com/lilymoonight/RDNA3-SparseAttn.git
```

Or install in editable mode from a local clone:

```bash
git clone https://github.com/lilymoonight/RDNA3-SparseAttn.git
cd RDNA3-SparseAttn
pip install -e .
```

Requirements: Python 3.10+ and PyTorch ROCm (`torch >= 2.4.0`) installed in your environment. No C++ compiler or separate ROCm SDK installation is required on Windows.

---

## Quickstart & API Examples

### 1. Drop-In `block_sparse_attn` Replacement (1 Line!)

Any existing codebase that imports CUDA `from block_sparse_attn import block_sparse_attn_func` (including upstream **FlashVSR / FlashVSR+**) can run directly on AMD RDNA3 Wave32 WMMA with zero code rewrites:

```python
import rdna3_sparse_attn as rsa

# Registers a lightweight sys.modules["block_sparse_attn"] shim (no-op if real CUDA package exists)
rsa.install_block_sparse_attn_shim()

from block_sparse_attn import block_sparse_attn_func  # Now powered by RDNA3 Wave32 WMMA!
```

### 2. Direct Block-Sparse FlashAttention-2 & Exact 4-Pass Radix TopK

```python
import torch
import rdna3_sparse_attn as rsa

# Zero-copy BSHD fast path: [B, S, H * 128]
B, H, Sq, Sk = 1, 12, 4096, 4096
q = torch.randn(B, Sq, H * 128, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, Sk, H * 128, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, Sk, H * 128, dtype=torch.bfloat16, device="cuda")

# Build a 128x128 block mask [B, H, Bq, Bk] using the 4-pass IEEE-754 MSD Radix TopK kernel
Bq, Bk = (Sq + 127) // 128, (Sk + 127) // 128
block_scores = torch.randn(B * H, Bq * Bk, dtype=torch.float32, device="cuda")
block_mask = rsa.exact_radix_topk_gt_mask(block_scores, k_idx=160).view(B, H, Bq, Bk)

# Execute deterministic BF16 Wave32 WMMA Block-Sparse FlashAttention-2
out = rsa.block_sparse_attn_bf16(q, k, v, num_heads=H, block_mask=block_mask, layout="bshd")

# Or simple 4D [B, H, S, 128] wrapper:
q_bhsd = q.view(B, Sq, H, 128).transpose(1, 2).contiguous()
k_bhsd = k.view(B, Sk, H, 128).transpose(1, 2).contiguous()
v_bhsd = v.view(B, Sk, H, 128).transpose(1, 2).contiguous()
out_bhsd = rsa.block_sparse_attn_func(q_bhsd, k_bhsd, v_bhsd, block_mask=block_mask)
```

### 3. Zero-MIOpen, Zero-Workspace 3D WMMA Convolution

```python
import torch
import rdna3_sparse_attn as rsa

x = torch.randn(1, 256, 5, 128, 128, dtype=torch.bfloat16, device="cuda")
w = torch.randn(256, 256, 3, 3, 3, dtype=torch.bfloat16, device="cuda")
b = torch.randn(256, dtype=torch.float32, device="cuda")

w_packed = rsa.pack_conv3d_3x3x3_c64(w)
# Automatically micro-chunks along T_out (<= 350 MB scratch) to avoid Windows 11 WDDM paging
y = rsa.conv3d_3x3x3_wmma_bf16(x, w_packed, b, c_out=256, kt=3)
```

### 4. One-Line Decoupled Runtime Adapters (SeedVR2 & FlashVSR)

```python
import rdna3_sparse_attn as rsa

# SeedVR2 (3B FP16/BF16 & 7B FP8) — zero edits to upstream files required
report = rsa.enable_seedvr2_rdna3_ops(dit=dit_model, vae=vae_model, patch_na=True)
print(report)
```

```python
import rdna3_sparse_attn as rsa

# FlashVSR / FlashVSR+ — auto-discovers pipe.TCDecoder & LQ_proj_in + installs block_sparse_attn shim
report = rsa.enable_flashvsr_rdna3_ops(pipe)
print(report)

# When updating streaming KV caches, clone the trailing slice so old frames are freed:
k_cache = rsa.clone_kv_window(k_cache, keep_tokens=max_cache_tokens, dim=1)
```

### 5. Windows 11 WDDM VRAM Telemetry & Phase Guard

```python
from rdna3_sparse_attn import flush_phase_cache, get_wddm_dedicated_vram_gb, recommend_safe_budget_gb

print("Live WDDM dedicated VRAM (GiB):", get_wddm_dedicated_vram_gb())
print("Recommended safe stage budget (GiB):", recommend_safe_budget_gb())
flush_phase_cache()  # Call between VAE Encode -> DiT -> VAE Decode
```

---

## Verification & Reproducible Benchmarks

Run the CPU fallback suite on any machine (no GPU needed):

```bash
python tests/test_cpu_fallback.py
```

Run the full 13-kernel RDNA3 GPU numerical parity suite:

```bash
python tests/test_parity.py
```

Run single-tenant kernel microbenchmarks on your own RDNA3 GPU (close heavy background GPU apps first; the script automatically warns if WDDM background VRAM usage is high):

```bash
python benchmarks/bench_rdna3_kernels.py --warmup 5 --iters 20
```

---

## Package Structure

```text
rdna3_sparse_attn/
├── runtime.py          # Zero-build HIPRTC compiler & disk-cached .hsaco loader (Win + Linux)
├── sparse_attn.py      # Wave32 WMMA Block-Sparse / Dense FlashAttention-2 + 4-Pass MSD Radix TopK
├── wmma_conv.py        # 2D 8x8 LDS-halo WMMA Conv2d (Past+Skip+Act) & zero-MIOpen 3D WMMA Conv3d
├── fused_dit_ops.py    # Strided RMSNorm, LayerNorm-1536, In-Place 3D RoPE, FP8 LUT, WinPart/Rev, Gather3x3
├── wddm_guard.py       # Windows 11 WDDM real physical Dedicated VRAM telemetry & phase-boundary flush
└── adapters/
    ├── seedvr2.py      # Runtime monkeypatch adapter for SeedVR2 3B / 7B FP8 (incl. 7.5 GB view-leak fix)
    └── flashvsr.py     # Runtime monkeypatch adapter for FlashVSR / FlashVSR+ (LQProj + NHWC TCDecoder)
```

---

## 中文简介 / 快速上手

**RDNA3-SparseAttn** 是一套面向 **AMD RDNA3（RX 7000 系列，`gfx1100–gfx1103`）** 的零编译 HIPRTC 算子库与运行时适配层，主打 **Windows 11 原生 ROCm（免 WSL2、免 Triton、免 MSVC/独立 SDK）** 与 Linux ROCm 双平台即装即用。

- **核心算子**：Wave32 WMMA 块稀疏 / 稠密 FlashAttention-2（支持 BSHD 零拷贝布局与 `block_sparse_attn_func` 兼容封装）、4-Pass IEEE-754 比特级精确 Radix TopK、零 MIOpen / 零工作区 2D（10×10 LDS Halo + 虚拟历史帧拼接 + Skip/激活融合）与 3D WMMA 卷积（带时序微切片防 WDDM 显存驱逐）、Strided D=128 RMSNorm、原地 3D RoPE、FP8-e4m3fn→BF16 256 项查表反量化。
- **解耦适配器**：通过纯运行时 monkeypatch 即可为 **FlashVSR / FlashVSR+** 与 **SeedVR2（3B / 7B Sharp FP8）** 接入上述算子，并自动修复 Windows ROCm 下的 MIOpen Conv3d NaN 彩条与 `InflatedCausalConv3d.memory` 7.5 GB 切片视图显存泄漏，无需修改或搬运上游源码。
- **RX 7900 XT (20 GB) 原生 Windows 11 实测（按精确输出像素吞吐 `MP/s` 统计）**：
  - **FlashVSR v1.1**（`1920×1024`，`1.97 MP/帧`，128 对齐 1080p 不分块）：同机原生 PyTorch 不分块直接 **`HIP OOM`（申请 `47.46 GiB` 掩码）**、分块 `512×512`（15 块，纯计算）为 `0.96 FPS / 1.88 MP/s`；接入 `RDNA3-SparseAttn` 后不分块直出达到 **`2.15 FPS / 4.24 MP/s`**（`sr=2.0, kv=2.0`，同机分块纯计算 **`2.25×`**）与 **`2.23 FPS / 4.39 MP/s`**（`sr=1.5, kv=3.0`，**`2.33×`**），峰值显存仅 **`6.61 GB`**、零分块接缝。
  - **SeedVR2-3B / 7B Sharp FP8**：7B `2048×3640`（`7.46 MP`）静态图 DiT **8.24×** 加速（`100.79s → 12.23s`），3B 17 帧 `1920×1080`（`2.07 MP`）视频 VAE 解码 **8.37×** 加速（`332.5s → 39.71s`，`0.56 MP/s`，峰值显存 `9.76 GB`）。
- **验证与压测**：安装后直接运行 `python tests/test_cpu_fallback.py`、`python tests/test_parity.py` 与 `python benchmarks/bench_rdna3_kernels.py`。

---

## License

Released under the [MIT License](LICENSE).
