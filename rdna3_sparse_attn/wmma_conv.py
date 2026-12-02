"""
Zero-MIOpen, zero-workspace 2D and 3D 3x3 Convolutions on RDNA3 Wave32 WMMA.

Provides mathematically equivalent BF16 (FP32-accumulator) convolution kernels that:
  - Avoid Windows ROCm MIOpen Conv3d NaN corruption completely.
  - Eliminate multi-GB im2col fallback workspaces in PyTorch ROCm.
  - Provide a 2D 8x8 spatial-tiled (10x10 LDS halo) 3x3 Conv2d with 5.76x lower global
    memory traffic, zero-copy `past_nhwc` virtual channel concatenation, and fused
    residual Skip + ReLU/SiLU epilogues.
  - Provide a 3D 3x3x3 / 1x3x3 WMMA Conv3d with automatic temporal micro-chunking
    (<= 350 MB temporary NHWC footprint) so Windows 11 WDDM never triggers PCIe paging.
  - Fall back transparently to exact PyTorch operators on CPU or non-RDNA3 GPUs.
"""

from __future__ import annotations

import contextlib
import ctypes
from typing import Optional

import torch
import torch.nn.functional as F

from .runtime import HipModuleCache, is_rdna3_wmma_supported, is_rocm_available

_HIP_WMMA_CONV_SRC = rb"""
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float fp32x8 __attribute__((ext_vector_type(8)));

struct alignas(16) ushort8_vec {
    unsigned short v[8];
};

__device__ __forceinline__ __bf16 u16_to_bf16(unsigned short u) {
    union { unsigned short u; __bf16 b; } c;
    c.u = u;
    return c.b;
}

__device__ __forceinline__ float u16_bf16_to_f32(unsigned short u) {
    union { unsigned int i; float f; } c;
    c.i = ((unsigned int)u) << 16;
    return c.f;
}

__device__ __forceinline__ unsigned short f32_to_u16_bf16(float f) {
    union { __bf16 b; unsigned short u; } c;
    c.b = (__bf16)f;
    return c.u;
}

/*
 * 1. 64-Pixel x 64-Channel 3x3 Conv2d on RDNA3 Wave32 WMMA
 *    - pad_mode: 0 = zero padding, 1 = replicate clamp
 *    - act_mode: 0 = none, 1 = ReLU, 2 = SiLU
 *    - Weight layout: [co_blk64, tap=9, ci_blk16, co=64, ci=16]
 */
extern "C" __global__ __launch_bounds__(128, 2)
void conv2d_3x3_c64_wmma_bf16_rdna3(
    const unsigned short* __restrict__ X_nhwc,
    const unsigned short* __restrict__ W_packed64,
    const float*          __restrict__ Bias,
    const unsigned short* __restrict__ Skip_nhwc,
    unsigned short*       __restrict__ Y_out,
    int N,
    int H,
    int W,
    int C_in,
    int C_out,
    int pad_mode,
    int act_mode,
    int out_nhwc
) {
    alignas(16) __shared__ unsigned short s_X[64][40];
    alignas(16) __shared__ unsigned short s_W[64][40];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int idx  = lane & 15;
    const int sub  = lane >> 4;

    const int hw = H * W;
    const int total_pixels = N * hw;
    const int C_in_blocks = C_in >> 4;
    const int co_blk = blockIdx.y;

    const int pix_local = tid >> 1;
    const int half_c    = (tid & 1) << 3;
    const int g_pix_ld  = blockIdx.x * 64 + pix_local;

    int n_ld = 0, y_ld = 0, x_ld = 0;
    if (g_pix_ld < total_pixels) {
        n_ld = g_pix_ld / hw;
        int rem = g_pix_ld - n_ld * hw;
        y_ld = rem / W;
        x_ld = rem - y_ld * W;
    }

    const unsigned short* W_co = W_packed64 + (size_t)co_blk * 9 * (size_t)C_in_blocks * 64 * 16;

    fp32x8 c_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tap = 0; tap < 9; ++tap) {
        int dy = (tap / 3) - 1;
        int dx = (tap % 3) - 1;
        int yy = y_ld + dy;
        int xx = x_ld + dx;
        bool valid_ld = false;
        if (g_pix_ld < total_pixels) {
            if (pad_mode == 1) {
                yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
                xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
                valid_ld = true;
            } else {
                valid_ld = (yy >= 0) && (yy < H) && (xx >= 0) && (xx < W);
            }
        }
        const unsigned short* X_pix = valid_ld
            ? (X_nhwc + (((size_t)n_ld * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx) * (size_t)C_in)
            : nullptr;
        const unsigned short* W_tap = W_co + (size_t)tap * (size_t)C_in_blocks * 64 * 16;

        int cib = 0;
        for (; cib + 1 < C_in_blocks; cib += 2) {
            if (valid_ld) {
                ushort8_vec xv0 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)cib * 16 + half_c);
                ushort8_vec xv1 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)(cib + 1) * 16 + half_c);
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c])      = xv0;
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][16 + half_c]) = xv1;
            } else {
                ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c])      = zv;
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][16 + half_c]) = zv;
            }

            ushort8_vec wv0 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)cib * 64 * 16 + pix_local * 16 + half_c);
            ushort8_vec wv1 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)(cib + 1) * 64 * 16 + pix_local * 16 + half_c);
            *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][half_c])      = wv0;
            *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][16 + half_c]) = wv1;
            __syncthreads();

            const int xr = wave * 16 + idx;
            bf16x16 x_f0, x_f1, w0, w1, w2, w3;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                x_f0[j] = u16_to_bf16(s_X[xr][j]);
                x_f1[j] = u16_to_bf16(s_X[xr][16 + j]);
                w0[j]   = u16_to_bf16(s_W[idx][j]);
                w1[j]   = u16_to_bf16(s_W[16 + idx][j]);
                w2[j]   = u16_to_bf16(s_W[32 + idx][j]);
                w3[j]   = u16_to_bf16(s_W[48 + idx][j]);
            }
            c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w0, c_acc0);
            c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w1, c_acc1);
            c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w2, c_acc2);
            c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w3, c_acc3);

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w0[j] = u16_to_bf16(s_W[idx][16 + j]);
                w1[j] = u16_to_bf16(s_W[16 + idx][16 + j]);
                w2[j] = u16_to_bf16(s_W[32 + idx][16 + j]);
                w3[j] = u16_to_bf16(s_W[48 + idx][16 + j]);
            }
            c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w0, c_acc0);
            c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w1, c_acc1);
            c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w2, c_acc2);
            c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w3, c_acc3);
            __syncthreads();
        }

        for (; cib < C_in_blocks; ++cib) {
            if (valid_ld) {
                ushort8_vec xv0 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)cib * 16 + half_c);
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c]) = xv0;
            } else {
                ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c]) = zv;
            }
            ushort8_vec wv0 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)cib * 64 * 16 + pix_local * 16 + half_c);
            *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][half_c]) = wv0;
            __syncthreads();

            const int xr = wave * 16 + idx;
            bf16x16 x_f0, w0, w1, w2, w3;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                x_f0[j] = u16_to_bf16(s_X[xr][j]);
                w0[j]   = u16_to_bf16(s_W[idx][j]);
                w1[j]   = u16_to_bf16(s_W[16 + idx][j]);
                w2[j]   = u16_to_bf16(s_W[32 + idx][j]);
                w3[j]   = u16_to_bf16(s_W[48 + idx][j]);
            }
            c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w0, c_acc0);
            c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w1, c_acc1);
            c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w2, c_acc2);
            c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w3, c_acc3);
            __syncthreads();
        }
    }

    const int co0 = co_blk * 64 + idx;
    const int co1 = co0 + 16;
    const int co2 = co0 + 32;
    const int co3 = co0 + 48;
    const float b0 = (Bias != nullptr && co0 < C_out) ? Bias[co0] : 0.0f;
    const float b1 = (Bias != nullptr && co1 < C_out) ? Bias[co1] : 0.0f;
    const float b2 = (Bias != nullptr && co2 < C_out) ? Bias[co2] : 0.0f;
    const float b3 = (Bias != nullptr && co3 < C_out) ? Bias[co3] : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pix_r = wave * 16 + (i << 1) + sub;
        int g_pix = blockIdx.x * 64 + pix_r;
        if (g_pix < total_pixels) {
            float v[4] = {
                c_acc0[i] + b0,
                c_acc1[i] + b1,
                c_acc2[i] + b2,
                c_acc3[i] + b3
            };
            int cos_arr[4] = {co0, co1, co2, co3};

            if (Skip_nhwc != nullptr) {
                size_t sk_base = (size_t)g_pix * (size_t)C_out;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (cos_arr[u] < C_out) {
                        v[u] += u16_bf16_to_f32(Skip_nhwc[sk_base + cos_arr[u]]);
                    }
                }
            }

            if (act_mode == 1) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = fmaxf(v[u], 0.0f);
            } else if (act_mode == 2) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = v[u] / (1.0f + __expf(-v[u]));
            }

            if (out_nhwc) {
                size_t y_base = (size_t)g_pix * (size_t)C_out;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (cos_arr[u] < C_out) Y_out[y_base + cos_arr[u]] = f32_to_u16_bf16(v[u]);
                }
            } else {
                int n_o = g_pix / hw;
                int hw_rem = g_pix - n_o * hw;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (cos_arr[u] < C_out) {
                        Y_out[((size_t)n_o * (size_t)C_out + (size_t)cos_arr[u]) * (size_t)hw + (size_t)hw_rem] = f32_to_u16_bf16(v[u]);
                    }
                }
            }
        }
    }
}

/*
 * 2. 2D 8x8 Spatial-Tiled (10x10 LDS Halo) 3x3 Conv2d on RDNA3 Wave32 WMMA
 *    Cuts global memory reads by 5.76x, supports zero-copy Past_nhwc virtual channel
 *    concatenation, and fuses Skip residual add + ReLU/SiLU epilogue.
 *    Weight layout: [co_blk64, ci_blk32, tap=9, co=64, ci=32]
 */
extern "C" __global__ __launch_bounds__(128, 2)
void conv2d_3x3_lds64_skip_wmma_bf16_rdna3(
    const unsigned short* __restrict__ X_nhwc,
    const unsigned short* __restrict__ Past_nhwc,
    const unsigned short* __restrict__ W_packed_lds64,
    const float*          __restrict__ Bias,
    const unsigned short* __restrict__ Skip_nhwc,
    unsigned short*       __restrict__ Y_nhwc,
    int N,
    int H,
    int W,
    int C_in,
    int C_out,
    int pad_mode,
    int act_mode
) {
    alignas(16) __shared__ unsigned short s_tile[10][10][40];
    alignas(16) __shared__ unsigned short s_W[64][40];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int idx  = lane & 15;
    const int sub  = lane >> 4;

    const int ox0 = blockIdx.x * 8;
    const int oy0 = blockIdx.y * 8;
    const int co_blks64 = C_out >> 6;
    const int n    = blockIdx.z / co_blks64;
    const int co64 = blockIdx.z - n * co_blks64;
    const int base_co = co64 << 6;
    const int ci_blks32 = C_in >> 5;
    const int ci_half32 = (Past_nhwc != nullptr) ? (ci_blks32 >> 1) : ci_blks32;
    const int c_src_stride = (Past_nhwc != nullptr) ? (C_in >> 1) : C_in;

    const int pix_a = wave * 16 + idx;
    const int py_a  = pix_a >> 3;
    const int px_a  = pix_a & 7;

    fp32x8 c0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8 c1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8 c2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp32x8 c3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int cib = 0; cib < ci_blks32; ++cib) {
        const unsigned short* src_base = (cib < ci_half32) ? X_nhwc : Past_nhwc;
        const int src_c_off = (cib < ci_half32) ? (cib * 32) : ((cib - ci_half32) * 32);

        for (int p = tid; p < 400; p += 128) {
            int pix_p = p >> 2;
            int vec_p = (p & 3) << 3;
            int ty = pix_p / 10;
            int tx = pix_p - ty * 10;
            int iy = oy0 - 1 + ty;
            int ix = ox0 - 1 + tx;
            bool valid = false;
            if (pad_mode == 1) {
                iy = iy < 0 ? 0 : (iy >= H ? H - 1 : iy);
                ix = ix < 0 ? 0 : (ix >= W ? W - 1 : ix);
                valid = true;
            } else {
                valid = (iy >= 0) && (iy < H) && (ix >= 0) && (ix < W);
            }
            if (valid) {
                const unsigned short* x_ptr = src_base + (((size_t)n * (size_t)H + (size_t)iy) * (size_t)W + (size_t)ix) * (size_t)c_src_stride + src_c_off + vec_p;
                *reinterpret_cast<ushort8_vec*>(&s_tile[ty][tx][vec_p]) = *reinterpret_cast<const ushort8_vec*>(x_ptr);
            } else {
                ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                *reinterpret_cast<ushort8_vec*>(&s_tile[ty][tx][vec_p]) = zv;
            }
        }
        __syncthreads();

        const unsigned short* W_cib = W_packed_lds64 + ((size_t)co64 * (size_t)ci_blks32 + (size_t)cib) * 9 * 64 * 32;
        #pragma nounroll
        for (int tap = 0; tap < 9; ++tap) {
            int dy = tap / 3;
            int dx = tap - dy * 3;
            const unsigned short* W_tap = W_cib + (size_t)tap * 64 * 32;
            #pragma unroll
            for (int p = tid; p < 256; p += 128) {
                int wr = p >> 2;
                int wc = (p & 3) << 3;
                *reinterpret_cast<ushort8_vec*>(&s_W[wr][wc]) = *reinterpret_cast<const ushort8_vec*>(W_tap + wr * 32 + wc);
            }
            __syncthreads();

            const unsigned short* sp = &s_tile[py_a + dy][px_a + dx][0];
            bf16x16 a0, a1, w0, w1, w2, w3;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                a0[j] = u16_to_bf16(sp[j]);
                a1[j] = u16_to_bf16(sp[16 + j]);
                w0[j] = u16_to_bf16(s_W[idx][j]);
                w1[j] = u16_to_bf16(s_W[16 + idx][j]);
                w2[j] = u16_to_bf16(s_W[32 + idx][j]);
                w3[j] = u16_to_bf16(s_W[48 + idx][j]);
            }
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, w3, c3);

            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w0[j] = u16_to_bf16(s_W[idx][16 + j]);
                w1[j] = u16_to_bf16(s_W[16 + idx][16 + j]);
                w2[j] = u16_to_bf16(s_W[32 + idx][16 + j]);
                w3[j] = u16_to_bf16(s_W[48 + idx][16 + j]);
            }
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, w3, c3);
            __syncthreads();
        }
    }

    const float b0 = (Bias != nullptr) ? Bias[base_co + idx]      : 0.0f;
    const float b1 = (Bias != nullptr) ? Bias[base_co + 16 + idx] : 0.0f;
    const float b2 = (Bias != nullptr) ? Bias[base_co + 32 + idx] : 0.0f;
    const float b3 = (Bias != nullptr) ? Bias[base_co + 48 + idx] : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pix_o = wave * 16 + (i << 1) + sub;
        int oy = oy0 + (pix_o >> 3);
        int ox = ox0 + (pix_o & 7);
        if (oy < H && ox < W) {
            float v[4] = {c0[i] + b0, c1[i] + b1, c2[i] + b2, c3[i] + b3};
            size_t pix_off = (((size_t)n * (size_t)H + (size_t)oy) * (size_t)W + (size_t)ox) * (size_t)C_out + base_co;
            if (Skip_nhwc != nullptr) {
                const unsigned short* skp = Skip_nhwc + pix_off;
                v[0] += u16_bf16_to_f32(skp[idx]);
                v[1] += u16_bf16_to_f32(skp[16 + idx]);
                v[2] += u16_bf16_to_f32(skp[32 + idx]);
                v[3] += u16_bf16_to_f32(skp[48 + idx]);
            }
            if (act_mode == 1) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = fmaxf(v[u], 0.0f);
            } else if (act_mode == 2) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = v[u] / (1.0f + __expf(-v[u]));
            }
            unsigned short* yp = Y_nhwc + pix_off;
            yp[idx]      = f32_to_u16_bf16(v[0]);
            yp[16 + idx] = f32_to_u16_bf16(v[1]);
            yp[32 + idx] = f32_to_u16_bf16(v[2]);
            yp[48 + idx] = f32_to_u16_bf16(v[3]);
        }
    }
}

/*
 * 3. Zero-Workspace RDNA3 Wave32 WMMA 3D Convolution (kt in {1, 3}, kh=3, kw=3, pad_hw=1, stride=1)
 *    - Input X_bthwc:  [B, T_in, H, W, C_in] BF16 contiguous
 *    - Weight W_p64:   [co_blk64, kt, tap=9, ci_blk16, co=64, ci=16] BF16 contiguous
 *    - Bias:           [C_out] FP32 (or nullptr)
 *    - Output Y_out:   out_bthwc=1 -> [B, T_out, H, W, C_out] BF16
 *                      out_bthwc=0 -> [B, C_out, T_out, H, W] BF16 (avoids 5D ROCm bank-conflict permute!)
 */
extern "C" __global__ __launch_bounds__(128, 2)
void conv3d_3x3x3_c64_wmma_bf16_rdna3(
    const unsigned short* __restrict__ X_bthwc,
    const unsigned short* __restrict__ W_packed64,
    const float*          __restrict__ Bias,
    unsigned short*       __restrict__ Y_out,
    int B,
    int T_in,
    int T_out,
    int H,
    int W,
    int C_in,
    int C_out,
    int kt,
    int out_bthwc
) {
    alignas(16) __shared__ unsigned short s_X[64][40];
    alignas(16) __shared__ unsigned short s_W[64][40];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int idx  = lane & 15;
    const int sub  = lane >> 4;

    const int hw = H * W;
    const int total_out_frames = B * T_out;
    const int total_pixels = total_out_frames * hw;
    const int C_in_blocks = C_in >> 4;
    const int co_blk = blockIdx.y;

    const int pix_local = tid >> 1;
    const int half_c    = (tid & 1) << 3;
    const int g_pix_ld  = blockIdx.x * 64 + pix_local;

    int b_ld = 0, tout_ld = 0, y_ld = 0, x_ld = 0;
    if (g_pix_ld < total_pixels) {
        int bt = g_pix_ld / hw;
        int rem = g_pix_ld - bt * hw;
        b_ld = bt / T_out;
        tout_ld = bt - b_ld * T_out;
        y_ld = rem / W;
        x_ld = rem - y_ld * W;
    }

    const size_t w_tap_stride = (size_t)C_in_blocks * 64 * 16;
    const size_t w_kt_stride  = (size_t)9 * w_tap_stride;
    const unsigned short* W_co = W_packed64 + (size_t)co_blk * (size_t)kt * w_kt_stride;

    fp32x8 c_acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc2 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp32x8 c_acc3 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int dt = 0; dt < kt; ++dt) {
        const size_t frame_in = (size_t)b_ld * (size_t)T_in + (size_t)(tout_ld + dt);
        const unsigned short* W_dt = W_co + (size_t)dt * w_kt_stride;

        for (int tap = 0; tap < 9; ++tap) {
            int dy = (tap / 3) - 1;
            int dx = (tap % 3) - 1;
            int yy = y_ld + dy;
            int xx = x_ld + dx;
            bool valid_ld = (g_pix_ld < total_pixels) && (yy >= 0) && (yy < H) && (xx >= 0) && (xx < W);
            const unsigned short* X_pix = valid_ld
                ? (X_bthwc + ((frame_in * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx) * (size_t)C_in)
                : nullptr;
            const unsigned short* W_tap = W_dt + (size_t)tap * w_tap_stride;

            int cib = 0;
            for (; cib + 1 < C_in_blocks; cib += 2) {
                if (valid_ld) {
                    ushort8_vec xv0 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)cib * 16 + half_c);
                    ushort8_vec xv1 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)(cib + 1) * 16 + half_c);
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c])      = xv0;
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][16 + half_c]) = xv1;
                } else {
                    ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c])      = zv;
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][16 + half_c]) = zv;
                }

                ushort8_vec wv0 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)cib * 64 * 16 + pix_local * 16 + half_c);
                ushort8_vec wv1 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)(cib + 1) * 64 * 16 + pix_local * 16 + half_c);
                *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][half_c])      = wv0;
                *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][16 + half_c]) = wv1;
                __syncthreads();

                const int xr = wave * 16 + idx;
                bf16x16 x_f0, x_f1, w0, w1, w2, w3;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    x_f0[j] = u16_to_bf16(s_X[xr][j]);
                    x_f1[j] = u16_to_bf16(s_X[xr][16 + j]);
                    w0[j]   = u16_to_bf16(s_W[idx][j]);
                    w1[j]   = u16_to_bf16(s_W[16 + idx][j]);
                    w2[j]   = u16_to_bf16(s_W[32 + idx][j]);
                    w3[j]   = u16_to_bf16(s_W[48 + idx][j]);
                }
                c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w0, c_acc0);
                c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w1, c_acc1);
                c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w2, c_acc2);
                c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w3, c_acc3);

                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    w0[j] = u16_to_bf16(s_W[idx][16 + j]);
                    w1[j] = u16_to_bf16(s_W[16 + idx][16 + j]);
                    w2[j] = u16_to_bf16(s_W[32 + idx][16 + j]);
                    w3[j] = u16_to_bf16(s_W[48 + idx][16 + j]);
                }
                c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w0, c_acc0);
                c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w1, c_acc1);
                c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w2, c_acc2);
                c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f1, w3, c_acc3);
                __syncthreads();
            }

            for (; cib < C_in_blocks; ++cib) {
                if (valid_ld) {
                    ushort8_vec xv0 = *reinterpret_cast<const ushort8_vec*>(X_pix + (size_t)cib * 16 + half_c);
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c]) = xv0;
                } else {
                    ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                    *reinterpret_cast<ushort8_vec*>(&s_X[pix_local][half_c]) = zv;
                }
                ushort8_vec wv0 = *reinterpret_cast<const ushort8_vec*>(W_tap + (size_t)cib * 64 * 16 + pix_local * 16 + half_c);
                *reinterpret_cast<ushort8_vec*>(&s_W[pix_local][half_c]) = wv0;
                __syncthreads();

                const int xr = wave * 16 + idx;
                bf16x16 x_f0, w0, w1, w2, w3;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    x_f0[j] = u16_to_bf16(s_X[xr][j]);
                    w0[j]   = u16_to_bf16(s_W[idx][j]);
                    w1[j]   = u16_to_bf16(s_W[16 + idx][j]);
                    w2[j]   = u16_to_bf16(s_W[32 + idx][j]);
                    w3[j]   = u16_to_bf16(s_W[48 + idx][j]);
                }
                c_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w0, c_acc0);
                c_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w1, c_acc1);
                c_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w2, c_acc2);
                c_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x_f0, w3, c_acc3);
                __syncthreads();
            }
        }
    }

    const int co0 = co_blk * 64 + idx;
    const int co1 = co0 + 16;
    const int co2 = co0 + 32;
    const int co3 = co0 + 48;
    const float b0 = (Bias != nullptr && co0 < C_out) ? Bias[co0] : 0.0f;
    const float b1 = (Bias != nullptr && co1 < C_out) ? Bias[co1] : 0.0f;
    const float b2 = (Bias != nullptr && co2 < C_out) ? Bias[co2] : 0.0f;
    const float b3 = (Bias != nullptr && co3 < C_out) ? Bias[co3] : 0.0f;

    const size_t thw = (size_t)T_out * (size_t)hw;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pix_r = wave * 16 + (i << 1) + sub;
        int g_pix = blockIdx.x * 64 + pix_r;
        if (g_pix < total_pixels) {
            float v[4] = { c_acc0[i] + b0, c_acc1[i] + b1, c_acc2[i] + b2, c_acc3[i] + b3 };
            int cos_arr[4] = {co0, co1, co2, co3};
            if (out_bthwc) {
                size_t y_base = (size_t)g_pix * (size_t)C_out;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (cos_arr[u] < C_out) {
                        Y_out[y_base + cos_arr[u]] = f32_to_u16_bf16(v[u]);
                    }
                }
            } else {
                int bt = g_pix / hw;
                int sp = g_pix - bt * hw;
                int b_o = bt / T_out;
                int t_o = bt - b_o * T_out;
                size_t sp_off = (size_t)t_o * (size_t)hw + (size_t)sp;
                size_t b_base = (size_t)b_o * (size_t)C_out * thw;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (cos_arr[u] < C_out) {
                        Y_out[b_base + (size_t)cos_arr[u] * thw + sp_off] = f32_to_u16_bf16(v[u]);
                    }
                }
            }
        }
    }
}
"""


class _Conv2d64Args(ctypes.Structure):
    _fields_ = [
        ("X_nhwc", ctypes.c_void_p),
        ("W_packed64", ctypes.c_void_p),
        ("Bias", ctypes.c_void_p),
        ("Skip_nhwc", ctypes.c_void_p),
        ("Y_out", ctypes.c_void_p),
        ("N", ctypes.c_int),
        ("H", ctypes.c_int),
        ("W", ctypes.c_int),
        ("C_in", ctypes.c_int),
        ("C_out", ctypes.c_int),
        ("pad_mode", ctypes.c_int),
        ("act_mode", ctypes.c_int),
        ("out_nhwc", ctypes.c_int),
    ]


class _Conv2dLDS64Args(ctypes.Structure):
    _fields_ = [
        ("X_nhwc", ctypes.c_void_p),
        ("Past_nhwc", ctypes.c_void_p),
        ("W_packed_lds64", ctypes.c_void_p),
        ("Bias", ctypes.c_void_p),
        ("Skip_nhwc", ctypes.c_void_p),
        ("Y_nhwc", ctypes.c_void_p),
        ("N", ctypes.c_int),
        ("H", ctypes.c_int),
        ("W", ctypes.c_int),
        ("C_in", ctypes.c_int),
        ("C_out", ctypes.c_int),
        ("pad_mode", ctypes.c_int),
        ("act_mode", ctypes.c_int),
    ]


class _Conv3d64Args(ctypes.Structure):
    _fields_ = [
        ("X_bthwc", ctypes.c_void_p),
        ("W_packed64", ctypes.c_void_p),
        ("Bias", ctypes.c_void_p),
        ("Y_out", ctypes.c_void_p),
        ("B", ctypes.c_int),
        ("T_in", ctypes.c_int),
        ("T_out", ctypes.c_int),
        ("H", ctypes.c_int),
        ("W", ctypes.c_int),
        ("C_in", ctypes.c_int),
        ("C_out", ctypes.c_int),
        ("kt", ctypes.c_int),
        ("out_bthwc", ctypes.c_int),
    ]


_MOD = HipModuleCache(
    module_name="rdna3_wmma_conv",
    source=_HIP_WMMA_CONV_SRC,
    kernel_names=(
        "conv2d_3x3_c64_wmma_bf16_rdna3",
        "conv2d_3x3_lds64_skip_wmma_bf16_rdna3",
        "conv3d_3x3x3_c64_wmma_bf16_rdna3",
    ),
)


def pack_conv2d_3x3_c64(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack a 3x3 Conv2d weight `[C_out, C_in, 3, 3]` into RDNA3 Wave32 WMMA layout:
      - `[co_blk64, ci_blk32, 9, 64, 32]` when `C_in % 32 == 0` and `C_out % 64 == 0`
        (enables the 2D 8x8 / 10x10 LDS halo kernel).
      - `[co_blk64, 9, ci_blk16, 64, 16]` otherwise (`C_in % 16 == 0`).
    """
    C_out, C_in, kh, kw = weight.shape
    assert kh == 3 and kw == 3 and C_in % 16 == 0, f"Expected (C_out, C_in%16==0, 3, 3), got {tuple(weight.shape)}"
    co_blks = (C_out + 63) // 64
    co_pad = co_blks * 64
    w = weight.detach().to(dtype=torch.bfloat16)
    if co_pad > C_out:
        w = F.pad(w, (0, 0, 0, 0, 0, 0, 0, co_pad - C_out))

    if C_in % 32 == 0 and C_out % 64 == 0:
        ci_blks32 = C_in // 32
        w_packed = w.reshape(co_blks, 64, ci_blks32, 32, 9).permute(0, 2, 4, 1, 3).contiguous()
    else:
        ci_blks = C_in // 16
        w_packed = w.reshape(co_blks, 64, ci_blks, 16, 9).permute(0, 4, 2, 1, 3).contiguous()

    b_f32 = torch.zeros((co_pad,), device=weight.device, dtype=torch.float32)
    if bias is not None:
        b_f32[:C_out] = bias.detach().to(dtype=torch.float32)
    return w_packed, b_f32


def unpack_conv2d_3x3_c64(w_packed: torch.Tensor, c_out: int) -> torch.Tensor:
    """Invert `pack_conv2d_3x3_c64` back to `[C_out, C_in, 3, 3]` (used for CPU / non-RDNA3 fallback)."""
    if w_packed.ndim == 4:
        return w_packed
    if w_packed.shape[-1] == 32:
        co_blks, ci_blks32, _, _, _ = w_packed.shape
        return w_packed.permute(0, 3, 1, 4, 2).reshape(co_blks * 64, ci_blks32 * 32, 3, 3)[:c_out].contiguous()
    co_blks, _, ci_blks16, _, _ = w_packed.shape
    return w_packed.permute(0, 3, 2, 4, 1).reshape(co_blks * 64, ci_blks16 * 16, 3, 3)[:c_out].contiguous()


def conv2d_3x3_wmma_bf16(
    x_nhwc: torch.Tensor,
    w_packed: torch.Tensor,
    bias_f32: Optional[torch.Tensor],
    c_out: int,
    skip_nhwc: Optional[torch.Tensor] = None,
    past_nhwc: Optional[torch.Tensor] = None,
    pad_mode: int = 0,
    act_mode: int = 0,
    out_nhwc: bool = True,
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Execute a 3x3 Conv2d on NHWC BF16 input using RDNA3 Wave32 WMMA (or exact PyTorch fallback).

    Args:
        x_nhwc: Input tensor `[N, H, W, C_x]`.
        w_packed: Packed weight from `pack_conv2d_3x3_c64`, or raw `[C_out, C_in, 3, 3]` tensor.
        bias_f32: Optional FP32/BF16 bias `[>= C_out]`.
        c_out: True output channel count.
        skip_nhwc: Optional residual tensor `[N, H, W, C_out]` fused before activation.
        past_nhwc: Optional second input `[N, H, W, C_x]` virtually concatenated along channels
                   inside the LDS halo kernel without materializing `torch.cat`.
        pad_mode: `0` = zero padding, `1` = replicate boundary clamp.
        act_mode: `0` = none, `1` = ReLU, `2` = SiLU.
        out_nhwc: If True returns `[N, H, W, C_out]`, else `[N, C_out, H, W]`.
    """
    use_hip = x_nhwc.is_cuda and is_rdna3_wmma_supported(x_nhwc.device.index or 0)
    if use_hip and w_packed.ndim == 4:
        w_packed, bias_f32 = pack_conv2d_3x3_c64(w_packed, bias_f32)

    if not use_hip:
        x_in = torch.cat([x_nhwc, past_nhwc], dim=-1) if past_nhwc is not None else x_nhwc
        x_nchw = x_in.permute(0, 3, 1, 2).contiguous()
        w_raw = unpack_conv2d_3x3_c64(w_packed, c_out).to(device=x_nchw.device, dtype=x_nchw.dtype)
        b_raw = bias_f32[:c_out].to(device=x_nchw.device, dtype=x_nchw.dtype) if bias_f32 is not None else None
        if pad_mode == 1:
            x_pad = F.pad(x_nchw, (1, 1, 1, 1), mode="replicate")
            y = F.conv2d(x_pad, w_raw, b_raw, stride=1, padding=0)
        else:
            y = F.conv2d(x_nchw, w_raw, b_raw, stride=1, padding=1)
        if skip_nhwc is not None:
            y = y + skip_nhwc.permute(0, 3, 1, 2)
        if act_mode == 1:
            y = F.relu(y)
        elif act_mode == 2:
            y = F.silu(y)
        y_final = y.permute(0, 2, 3, 1).contiguous() if out_nhwc else y.contiguous()
        if out_buf is not None:
            out_buf.copy_(y_final)
            return out_buf
        return y_final

    x_c = x_nhwc if (x_nhwc.dtype == torch.bfloat16 and x_nhwc.is_contiguous()) else x_nhwc.to(torch.bfloat16).contiguous()
    p_c = None
    if past_nhwc is not None:
        p_c = past_nhwc if (past_nhwc.dtype == torch.bfloat16 and past_nhwc.is_contiguous()) else past_nhwc.to(torch.bfloat16).contiguous()
    sk_c = None
    if skip_nhwc is not None:
        sk_c = skip_nhwc if (skip_nhwc.dtype == torch.bfloat16 and skip_nhwc.is_contiguous()) else skip_nhwc.to(torch.bfloat16).contiguous()
    b_c = None
    if bias_f32 is not None:
        b_c = bias_f32 if (bias_f32.dtype == torch.float32 and bias_f32.is_contiguous()) else bias_f32.float().contiguous()

    N, H, W, C_x = x_c.shape
    C_in = (C_x * 2) if p_c is not None else C_x
    sk_ptr = sk_c.data_ptr() if sk_c is not None else 0
    b_ptr = b_c.data_ptr() if b_c is not None else 0

    if w_packed.shape[-1] == 32 and out_nhwc:
        out = out_buf if out_buf is not None else torch.empty((N, H, W, c_out), device=x_c.device, dtype=torch.bfloat16)
        args = _Conv2dLDS64Args(
            x_c.data_ptr(),
            p_c.data_ptr() if p_c is not None else 0,
            w_packed.data_ptr(),
            b_ptr,
            sk_ptr,
            out.data_ptr(),
            N, H, W, C_in, c_out, int(pad_mode), int(act_mode),
        )
        _MOD.launch(
            "conv2d_3x3_lds64_skip_wmma_bf16_rdna3",
            grid=((W + 7) // 8, (H + 7) // 8, N * (c_out // 64)),
            block=(128, 1, 1),
            args_struct=args,
            device=x_c.device,
        )
        return out

    if p_c is not None:
        x_c = torch.cat([x_c, p_c], dim=-1).contiguous()
        C_in = x_c.shape[-1]

    if out_buf is not None:
        out = out_buf
    else:
        out = (
            torch.empty((N, H, W, c_out), device=x_c.device, dtype=torch.bfloat16)
            if out_nhwc
            else torch.empty((N, c_out, H, W), device=x_c.device, dtype=torch.bfloat16)
        )
    args = _Conv2d64Args(
        x_c.data_ptr(), w_packed.data_ptr(), b_ptr, sk_ptr, out.data_ptr(),
        N, H, W, C_in, c_out, int(pad_mode), int(act_mode), 1 if out_nhwc else 0,
    )
    _MOD.launch(
        "conv2d_3x3_c64_wmma_bf16_rdna3",
        grid=((N * H * W + 63) // 64, (c_out + 63) // 64, 1),
        block=(128, 1, 1),
        args_struct=args,
        device=x_c.device,
    )
    return out


def pack_conv3d_3x3x3_c64(weight: torch.Tensor) -> torch.Tensor:
    """
    Pack a 3D Conv weight `[C_out, C_in, kt, 3, 3]` into RDNA3 Wave32 WMMA layout
    `[co_blk64, kt, 9, ci_blk16, 64, 16]` (BF16 contiguous).
    """
    co, ci, kt, kh, kw = weight.shape
    assert kh == 3 and kw == 3 and ci % 16 == 0 and co % 64 == 0, (
        f"Expected (C_out%64==0, C_in%16==0, kt, 3, 3), got {tuple(weight.shape)}"
    )
    w_bf16 = weight.detach().to(torch.bfloat16).contiguous()
    return w_bf16.view(co // 64, 64, ci // 16, 16, kt, 9).permute(0, 4, 5, 2, 1, 3).contiguous()


def unpack_conv3d_3x3x3_c64(w_packed: torch.Tensor) -> torch.Tensor:
    """Invert `pack_conv3d_3x3x3_c64` back to `[C_out, C_in, kt, 3, 3]`."""
    if w_packed.ndim == 5:
        return w_packed
    co_blks, kt, _, ci_blks, _, _ = w_packed.shape
    return w_packed.permute(0, 4, 3, 5, 1, 2).reshape(co_blks * 64, ci_blks * 16, kt, 3, 3).contiguous()


def _conv3d_3x3x3_wmma_chunk(
    x_bcthw: torch.Tensor,
    w_packed: torch.Tensor,
    bias_f32: Optional[torch.Tensor],
    c_out: int,
    kt: int,
) -> torch.Tensor:
    B, C_in, T_in, H, W = x_bcthw.shape
    T_out = T_in - kt + 1
    x_bthwc = x_bcthw.permute(0, 2, 3, 4, 1).to(torch.bfloat16).contiguous()
    y_bcthw = torch.empty((B, c_out, T_out, H, W), dtype=torch.bfloat16, device=x_bcthw.device)

    total_pixels = B * T_out * H * W
    args = _Conv3d64Args(
        X_bthwc=x_bthwc.data_ptr(),
        W_packed64=w_packed.data_ptr(),
        Bias=bias_f32.data_ptr() if bias_f32 is not None else 0,
        Y_out=y_bcthw.data_ptr(),
        B=B,
        T_in=T_in,
        T_out=T_out,
        H=H,
        W=W,
        C_in=C_in,
        C_out=c_out,
        kt=kt,
        out_bthwc=0,
    )
    _MOD.launch(
        "conv3d_3x3x3_c64_wmma_bf16_rdna3",
        grid=((total_pixels + 63) // 64, c_out // 64, 1),
        block=(128, 1, 1),
        args_struct=args,
        device=x_bcthw.device,
    )
    return y_bcthw


def conv3d_3x3x3_wmma_bf16(
    x_bcthw: torch.Tensor,
    w_packed: torch.Tensor,
    bias_f32: Optional[torch.Tensor],
    c_out: int,
    kt: int,
    max_chunk_bytes: int = 350_000_000,
) -> torch.Tensor:
    """
    Execute an exact zero-MIOpen, zero-workspace 3D convolution
    `[B, C_in, T_in, H, W] -> [B, C_out, T_in - kt + 1, H, W]` with `stride=1, padding=(0, 1, 1)`.

    Automatically micro-chunks along `T_out` when the per-frame footprint is large so temporary
    NHWC scratch stays under `max_chunk_bytes` (preventing Windows 11 WDDM VRAM eviction).
    Falls back to exact `F.conv3d` on CPU or non-RDNA3 GPUs.
    """
    use_hip = x_bcthw.is_cuda and is_rdna3_wmma_supported(x_bcthw.device.index or 0)
    if not use_hip:
        w_raw = unpack_conv3d_3x3x3_c64(w_packed).to(device=x_bcthw.device, dtype=x_bcthw.dtype)
        b_raw = bias_f32[:c_out].to(device=x_bcthw.device, dtype=x_bcthw.dtype) if bias_f32 is not None else None
        return F.conv3d(x_bcthw, w_raw, b_raw, stride=1, padding=(0, 1, 1))

    if w_packed.ndim == 5:
        w_packed = pack_conv3d_3x3x3_c64(w_packed)
    b_c = None
    if bias_f32 is not None:
        b_c = bias_f32 if (bias_f32.dtype == torch.float32 and bias_f32.is_contiguous()) else bias_f32.float().contiguous()

    B, C_in, T_in, H, W = x_bcthw.shape
    T_out = T_in - kt + 1
    frame_bytes = B * H * W * max(C_in, c_out) * 2
    max_t_step = max(1, int(max_chunk_bytes // max(frame_bytes, 1)))
    if T_out <= max_t_step or T_out <= 1:
        out = _conv3d_3x3x3_wmma_chunk(x_bcthw, w_packed, b_c, c_out, kt)
    else:
        out = torch.empty((B, c_out, T_out, H, W), dtype=torch.bfloat16, device=x_bcthw.device)
        for t0 in range(0, T_out, max_t_step):
            t1 = min(T_out, t0 + max_t_step)
            x_sub = x_bcthw[:, :, t0 : t1 + kt - 1, :, :]
            y_sub = _conv3d_3x3x3_wmma_chunk(x_sub, w_packed, b_c, c_out, kt)
            out[:, :, t0:t1, :, :].copy_(y_sub)
    return out if x_bcthw.dtype == torch.bfloat16 else out.to(x_bcthw.dtype)


def conv3d_2d_temporal_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
    groups: int,
) -> torch.Tensor:
    """
    Exact Conv3d decomposed into 2D `F.conv2d` taps along the temporal dimension.
    Avoids both PyTorch ROCm's multi-GB 3D im2col workspace and Windows MIOpen Conv3d NaNs
    for small-channel or strided Conv3d layers.
    """
    B, C_in, T_in, H, W = x.shape
    C_out, _, kt, _, _ = weight.shape
    st, sh, sw = stride
    pt, ph, pw = padding
    dt_dil, dh, dw = dilation
    if pt != 0 or dt_dil != 1:
        return F.conv3d(x, weight, bias, stride, padding, dilation, groups)

    T_out = (T_in - kt) // st + 1
    disable_miopen = x.is_cuda and x.dtype == torch.bfloat16 and is_rocm_available()
    ctx = torch.backends.cudnn.flags(enabled=False) if disable_miopen else contextlib.nullcontext()
    out = None
    with ctx:
        for k in range(kt):
            x_slice = x[:, :, k : k + T_out * st : st, :, :]
            x_2d = x_slice.permute(0, 2, 1, 3, 4).reshape(B * T_out, C_in, H, W).contiguous()
            w_2d = weight[:, :, k, :, :].contiguous()
            b_k = bias if k == 0 else None
            y_2d = F.conv2d(x_2d, w_2d, b_k, (sh, sw), (ph, pw), (dh, dw), groups)
            if out is None:
                out = y_2d
            else:
                out.add_(y_2d)
    assert out is not None
    _, _, Ho, Wo = out.shape
    return out.view(B, T_out, C_out, Ho, Wo).permute(0, 2, 1, 3, 4).contiguous()
