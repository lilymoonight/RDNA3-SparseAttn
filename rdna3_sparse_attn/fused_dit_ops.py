"""
Fused RDNA3 Wave32 DiT Primitives (RMSNorm, LayerNorm, 3D RoPE, FP8 LUT, Window Partition, 3x3 Gather).

All functions automatically fall back to mathematically equivalent PyTorch operations on CPU
or non-RDNA3 GPUs so user code stays portable across hardware.
"""

from __future__ import annotations

import ctypes
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .runtime import HipModuleCache, is_rdna3_wmma_supported

_HIP_FUSED_DIT_SRC = rb"""
struct alignas(16) ushort8_vec {
    unsigned short v[8];
};

struct alignas(8) ushort4_vec {
    unsigned short v[4];
};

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
 * 1. Single-Pass Wave32 RMSNorm for D=128 on Strided (L, H, 128) BF16 -> Contiguous (L, H, 128) BF16
 *    Reads directly from QKV unbind views without .contiguous()!
 */
extern "C" __global__ __launch_bounds__(128, 4)
void fused_rmsnorm_d128_strided_bf16_rdna3(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Gamma,
    unsigned short*       __restrict__ Out,
    int L,
    int H,
    long long stride_l,
    long long stride_h,
    float eps
) {
    const int wave_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vec_id = blockIdx.x * 4 + wave_in_blk;
    if (vec_id >= L * H) return;

    const int l = vec_id / H;
    const int h = vec_id - l * H;
    const unsigned short* x_ptr = X + (size_t)l * (size_t)stride_l + (size_t)h * (size_t)stride_h + (lane << 2);
    ushort4_vec xv = *reinterpret_cast<const ushort4_vec*>(x_ptr);

    float x0 = u16_bf16_to_f32(xv.v[0]);
    float x1 = u16_bf16_to_f32(xv.v[1]);
    float x2 = u16_bf16_to_f32(xv.v[2]);
    float x3 = u16_bf16_to_f32(xv.v[3]);
    float sum_sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 32);
    }
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

    ushort4_vec ov;
    if (Gamma != nullptr) {
        ushort4_vec gv = *reinterpret_cast<const ushort4_vec*>(Gamma + (lane << 2));
        ov.v[0] = f32_to_u16_bf16(x0 * inv_rms * u16_bf16_to_f32(gv.v[0]));
        ov.v[1] = f32_to_u16_bf16(x1 * inv_rms * u16_bf16_to_f32(gv.v[1]));
        ov.v[2] = f32_to_u16_bf16(x2 * inv_rms * u16_bf16_to_f32(gv.v[2]));
        ov.v[3] = f32_to_u16_bf16(x3 * inv_rms * u16_bf16_to_f32(gv.v[3]));
    } else {
        ov.v[0] = f32_to_u16_bf16(x0 * inv_rms);
        ov.v[1] = f32_to_u16_bf16(x1 * inv_rms);
        ov.v[2] = f32_to_u16_bf16(x2 * inv_rms);
        ov.v[3] = f32_to_u16_bf16(x3 * inv_rms);
    }
    unsigned short* out_ptr = Out + (size_t)vec_id * 128 + (lane << 2);
    *reinterpret_cast<ushort4_vec*>(out_ptr) = ov;
}

/*
 * 2. Fused Vectorized BF16 RMSNorm + Optional SiLU for any C % 8 == 0
 */
extern "C" __global__ __launch_bounds__(256)
void fused_rmsnorm_act_bf16_rdna3(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Gamma,
    unsigned short*       __restrict__ Out,
    int C,
    float eps,
    int apply_silu
) {
    __shared__ float s_sq[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const unsigned short* x_row = X + (size_t)row * (size_t)C;
    unsigned short* o_row = Out + (size_t)row * (size_t)C;

    float local_sq = 0.0f;
    for (int c = tid * 8; c < C; c += 2048) {
        ushort8_vec xv = *reinterpret_cast<const ushort8_vec*>(x_row + c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vf = u16_bf16_to_f32(xv.v[j]);
            local_sq += vf * vf;
        }
    }

    local_sq += __shfl_xor(local_sq, 16);
    local_sq += __shfl_xor(local_sq, 8);
    local_sq += __shfl_xor(local_sq, 4);
    local_sq += __shfl_xor(local_sq, 2);
    local_sq += __shfl_xor(local_sq, 1);
    if (lane == 0) s_sq[wave] = local_sq;
    __syncthreads();

    float tot_sq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wave == 0) {
        tot_sq += __shfl_xor(tot_sq, 4);
        tot_sq += __shfl_xor(tot_sq, 2);
        tot_sq += __shfl_xor(tot_sq, 1);
        if (lane == 0) s_sq[0] = rsqrtf(tot_sq / (float)C + eps);
    }
    __syncthreads();
    const float inv_rms = s_sq[0];

    for (int c = tid * 8; c < C; c += 2048) {
        ushort8_vec xv = *reinterpret_cast<const ushort8_vec*>(x_row + c);
        ushort8_vec gv = *reinterpret_cast<const ushort8_vec*>(Gamma + c);
        ushort8_vec ov;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vf = u16_bf16_to_f32(xv.v[j]);
            float gf = u16_bf16_to_f32(gv.v[j]);
            float y = u16_bf16_to_f32(f32_to_u16_bf16(vf * inv_rms)) * gf;
            if (apply_silu) {
                float yb = u16_bf16_to_f32(f32_to_u16_bf16(y));
                y = yb / (1.0f + __expf(-yb));
            }
            ov.v[j] = f32_to_u16_bf16(y);
        }
        *reinterpret_cast<ushort8_vec*>(o_row + c) = ov;
    }
}

/*
 * 3. Fused Affine LayerNorm(1536, weight, bias) in BF16
 */
extern "C" __global__ __launch_bounds__(256)
void fused_layernorm_affine_1536_bf16_rdna3(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Weight,
    const unsigned short* __restrict__ Bias,
    unsigned short*       __restrict__ Out,
    float eps
) {
    __shared__ float s_mean[8];
    __shared__ float s_var[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const unsigned short* x_row = X + (size_t)row * 1536;
    unsigned short* o_row = Out + (size_t)row * 1536;

    float vals[6];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float v = u16_bf16_to_f32(x_row[tid * 6 + j]);
        vals[j] = v;
        sum += v;
    }

    sum += __shfl_xor(sum, 16);
    sum += __shfl_xor(sum, 8);
    sum += __shfl_xor(sum, 4);
    sum += __shfl_xor(sum, 2);
    sum += __shfl_xor(sum, 1);
    if (lane == 0) s_mean[wave] = sum;
    __syncthreads();

    float tot_sum = (tid < 8) ? s_mean[tid] : 0.0f;
    if (wave == 0) {
        tot_sum += __shfl_xor(tot_sum, 4);
        tot_sum += __shfl_xor(tot_sum, 2);
        tot_sum += __shfl_xor(tot_sum, 1);
        if (lane == 0) s_mean[0] = tot_sum * (1.0f / 1536.0f);
    }
    __syncthreads();
    const float mean = s_mean[0];

    float sq_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float d = vals[j] - mean;
        vals[j] = d;
        sq_sum += d * d;
    }

    sq_sum += __shfl_xor(sq_sum, 16);
    sq_sum += __shfl_xor(sq_sum, 8);
    sq_sum += __shfl_xor(sq_sum, 4);
    sq_sum += __shfl_xor(sq_sum, 2);
    sq_sum += __shfl_xor(sq_sum, 1);
    if (lane == 0) s_var[wave] = sq_sum;
    __syncthreads();

    float tot_sq = (tid < 8) ? s_var[tid] : 0.0f;
    if (wave == 0) {
        tot_sq += __shfl_xor(tot_sq, 4);
        tot_sq += __shfl_xor(tot_sq, 2);
        tot_sq += __shfl_xor(tot_sq, 1);
        if (lane == 0) s_var[0] = rsqrtf(tot_sq * (1.0f / 1536.0f) + eps);
    }
    __syncthreads();
    const float inv_std = s_var[0];

    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        int c = tid * 6 + j;
        float w = u16_bf16_to_f32(Weight[c]);
        float b = u16_bf16_to_f32(Bias[c]);
        o_row[c] = f32_to_u16_bf16(vals[j] * inv_std * w + b);
    }
}

/*
 * 4. Fused In-Place 3D RoPE on Contiguous (L, H, D) BF16 Q and K simultaneously
 *    Interleaved pair convention:
 *      y[2i]   = x[2i]   * cos[2i]   - x[2i+1] * sin[2i]
 *      y[2i+1] = x[2i+1] * cos[2i+1] + x[2i]   * sin[2i+1]
 */
extern "C" __global__ __launch_bounds__(64, 8)
void fused_rope_qk_nhd_inplace_bf16_rdna3(
    unsigned short* __restrict__ Q,
    unsigned short* __restrict__ K,
    const float*    __restrict__ Cos,
    const float*    __restrict__ Sin,
    int L,
    int H,
    int D,
    int rot_dim
) {
    const int l = blockIdx.x;
    const int h = blockIdx.y;
    const int pair = threadIdx.x;
    const int d0 = pair << 1;
    if (d0 + 1 >= rot_dim) return;

    const size_t f_off = (size_t)l * (size_t)rot_dim + (size_t)d0;
    const float c0 = Cos[f_off];
    const float c1 = Cos[f_off + 1];
    const float s0 = Sin[f_off];
    const float s1 = Sin[f_off + 1];

    const size_t base = ((size_t)l * (size_t)H + (size_t)h) * (size_t)D + (size_t)d0;

    float q0 = u16_bf16_to_f32(Q[base]);
    float q1 = u16_bf16_to_f32(Q[base + 1]);
    Q[base]     = f32_to_u16_bf16(q0 * c0 - q1 * s0);
    Q[base + 1] = f32_to_u16_bf16(q1 * c1 + q0 * s1);

    if (K != nullptr) {
        float k0 = u16_bf16_to_f32(K[base]);
        float k1 = u16_bf16_to_f32(K[base + 1]);
        K[base]     = f32_to_u16_bf16(k0 * c0 - k1 * s0);
        K[base + 1] = f32_to_u16_bf16(k1 * c1 + k0 * s1);
    }
}

/*
 * 5. Fast Vectorized FP8-e4m3fn -> BF16 256-Entry LDS LUT Dequantizer
 */
extern "C" __global__ __launch_bounds__(256, 4)
void fast_fp8_e4m3fn_to_bf16_rdna3(
    const unsigned int*   __restrict__ Src_u32,
    const unsigned short* __restrict__ Lut256,
    ushort4_vec*          __restrict__ Dst_u16x4,
    long long n_quads
) {
    __shared__ unsigned short s_lut[256];
    s_lut[threadIdx.x] = Lut256[threadIdx.x];
    __syncthreads();

    long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
    long long stride = (long long)gridDim.x * 256;
    for (; idx < n_quads; idx += stride) {
        unsigned int packed = Src_u32[idx];
        ushort4_vec out;
        out.v[0] = s_lut[ packed        & 255u];
        out.v[1] = s_lut[(packed >>  8) & 255u];
        out.v[2] = s_lut[(packed >> 16) & 255u];
        out.v[3] = s_lut[(packed >> 24) & 255u];
        Dst_u16x4[idx] = out;
    }
}

/*
 * 6. 5-in-1 Fused QKV Split + RMSNorm(Q,K) + 3D RoPE(Q,K) + WindowPartition3D((2,8,8), C=1536)
 */
extern "C" __global__ __launch_bounds__(256)
void fused_qkv_rmsnorm_rope_winpart_1536_bf16_rdna3(
    const unsigned short* __restrict__ QKV,
    const unsigned short* __restrict__ Wq,
    const unsigned short* __restrict__ Wk,
    const float*          __restrict__ CosSin,
    unsigned short*       __restrict__ Q_win,
    unsigned short*       __restrict__ K_win,
    unsigned short*       __restrict__ V_win,
    int f,
    int h,
    int w,
    float eps
) {
    __shared__ float s_q[8];
    __shared__ float s_k[8];

    const int tok = blockIdx.x;
    const int fhw = f * h * w;
    const int b = tok / fhw;
    const int s_idx = tok - b * fhw;
    const int hw = h * w;
    const int tf = s_idx / hw;
    const int rem = s_idx - tf * hw;
    const int th = rem / w;
    const int tw = rem - th * w;

    const int nf = f >> 1;
    const int nh = h >> 3;
    const int nw = w >> 3;
    const int win_id = (((b * nf + (tf >> 1)) * nh + (th >> 3)) * nw + (tw >> 3));
    const int tok_in_win = ((tf & 1) << 6) | ((th & 7) << 3) | (tw & 7);
    const size_t dst_off = ((size_t)win_id * 128 + (size_t)tok_in_win) * 1536;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const unsigned short* qkv_row = QKV + (size_t)tok * 4608;
    const unsigned short* q_in = qkv_row;
    const unsigned short* k_in = qkv_row + 1536;
    const unsigned short* v_in = qkv_row + 3072;
    const float* cs_row = CosSin + (size_t)s_idx * 128;

    unsigned short* q_out = Q_win + dst_off;
    unsigned short* k_out = K_win + dst_off;
    unsigned short* v_out = V_win + dst_off;

    float q_vals[6];
    float k_vals[6];
    float q_sq = 0.0f;
    float k_sq = 0.0f;

    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int i0 = (tid * 3 + m) * 2;
        v_out[i0]     = v_in[i0];
        v_out[i0 + 1] = v_in[i0 + 1];

        float q0 = u16_bf16_to_f32(q_in[i0]);
        float q1 = u16_bf16_to_f32(q_in[i0 + 1]);
        float k0 = u16_bf16_to_f32(k_in[i0]);
        float k1 = u16_bf16_to_f32(k_in[i0 + 1]);
        q_vals[m * 2]     = q0;
        q_vals[m * 2 + 1] = q1;
        k_vals[m * 2]     = k0;
        k_vals[m * 2 + 1] = k1;
        q_sq += q0 * q0 + q1 * q1;
        k_sq += k0 * k0 + k1 * k1;
    }

    q_sq += __shfl_xor(q_sq, 16); k_sq += __shfl_xor(k_sq, 16);
    q_sq += __shfl_xor(q_sq, 8);  k_sq += __shfl_xor(k_sq, 8);
    q_sq += __shfl_xor(q_sq, 4);  k_sq += __shfl_xor(k_sq, 4);
    q_sq += __shfl_xor(q_sq, 2);  k_sq += __shfl_xor(k_sq, 2);
    q_sq += __shfl_xor(q_sq, 1);  k_sq += __shfl_xor(k_sq, 1);
    if (lane == 0) {
        s_q[wave] = q_sq;
        s_k[wave] = k_sq;
    }
    __syncthreads();

    if (wave == 0) {
        float tq = (tid < 8) ? s_q[tid] : 0.0f;
        float tk = (tid < 8) ? s_k[tid] : 0.0f;
        tq += __shfl_xor(tq, 4); tk += __shfl_xor(tk, 4);
        tq += __shfl_xor(tq, 2); tk += __shfl_xor(tk, 2);
        tq += __shfl_xor(tq, 1); tk += __shfl_xor(tk, 1);
        if (lane == 0) {
            s_q[0] = rsqrtf(tq * (1.0f / 1536.0f) + eps);
            s_k[0] = rsqrtf(tk * (1.0f / 1536.0f) + eps);
        }
    }
    __syncthreads();
    const float inv_rq = s_q[0];
    const float inv_rk = s_k[0];

    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        int pair_g = tid * 3 + m;
        int pair_h = pair_g & 63;
        int i0 = pair_g * 2;

        float wq0 = u16_bf16_to_f32(Wq[i0]);
        float wq1 = u16_bf16_to_f32(Wq[i0 + 1]);
        float wk0 = u16_bf16_to_f32(Wk[i0]);
        float wk1 = u16_bf16_to_f32(Wk[i0 + 1]);

        float nq0 = u16_bf16_to_f32(f32_to_u16_bf16(q_vals[m * 2]     * inv_rq)) * wq0;
        float nq1 = u16_bf16_to_f32(f32_to_u16_bf16(q_vals[m * 2 + 1] * inv_rq)) * wq1;
        float nk0 = u16_bf16_to_f32(f32_to_u16_bf16(k_vals[m * 2]     * inv_rk)) * wk0;
        float nk1 = u16_bf16_to_f32(f32_to_u16_bf16(k_vals[m * 2 + 1] * inv_rk)) * wk1;

        float cs = cs_row[pair_h * 2];
        float sn = cs_row[pair_h * 2 + 1];

        q_out[i0]     = f32_to_u16_bf16(nq0 * cs - nq1 * sn);
        q_out[i0 + 1] = f32_to_u16_bf16(nq0 * sn + nq1 * cs);
        k_out[i0]     = f32_to_u16_bf16(nk0 * cs - nk1 * sn);
        k_out[i0 + 1] = f32_to_u16_bf16(nk0 * sn + nk1 * cs);
    }
}

/*
 * 7. Vectorized WindowPartition3D.reverse (win=(2,8,8), C=1536)
 */
extern "C" __global__ __launch_bounds__(192)
void fused_winrev_1536_bf16_rdna3(
    const unsigned short* __restrict__ X_win,
    unsigned short*       __restrict__ Out,
    int f,
    int h,
    int w
) {
    const int tok = blockIdx.x;
    const int fhw = f * h * w;
    const int b = tok / fhw;
    const int s_idx = tok - b * fhw;
    const int hw = h * w;
    const int tf = s_idx / hw;
    const int rem = s_idx - tf * hw;
    const int th = rem / w;
    const int tw = rem - th * w;

    const int nf = f >> 1;
    const int nh = h >> 3;
    const int nw = w >> 3;
    const int win_id = (((b * nf + (tf >> 1)) * nh + (th >> 3)) * nw + (tw >> 3));
    const int tok_in_win = ((tf & 1) << 6) | ((th & 7) << 3) | (tw & 7);

    const size_t src_off = ((size_t)win_id * 128 + (size_t)tok_in_win) * 1536 + threadIdx.x * 8;
    const size_t dst_off = (size_t)tok * 1536 + threadIdx.x * 8;
    *reinterpret_cast<ushort8_vec*>(Out + dst_off) = *reinterpret_cast<const ushort8_vec*>(X_win + src_off);
}

/*
 * 8. Vectorized 128-bit 3x3 Replicate-Clamped Gather for Stride-2 CausalConv3d -> GEMM
 */
extern "C" __global__ __launch_bounds__(256)
void gather_3x3_replicate_nhwc_bf16_rdna3(
    const unsigned short* __restrict__ Seq_nhwc,
    unsigned short*       __restrict__ Col_out,
    int H,
    int W,
    int C_in,
    int kt
) {
    const int m = blockIdx.x;
    const int tap = blockIdx.y;
    const int hw = H * W;
    const int t_out = m / hw;
    const int rem = m - t_out * hw;
    const int y = rem / W;
    const int x = rem - y * W;

    const int dy = (tap / 3) - 1;
    const int dx = (tap % 3) - 1;
    const int yy = (y + dy < 0) ? 0 : ((y + dy >= H) ? (H - 1) : (y + dy));
    const int xx = (x + dx < 0) ? 0 : ((x + dx >= W) ? (W - 1) : (x + dx));
    const int t_in = kt + (t_out << 1);

    const unsigned short* src = Seq_nhwc + (((size_t)t_in * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx) * (size_t)C_in;
    unsigned short* dst = Col_out + ((size_t)m * 9 + (size_t)tap) * (size_t)C_in;

    for (int c = threadIdx.x * 8; c < C_in; c += 2048) {
        *reinterpret_cast<ushort8_vec*>(dst + c) = *reinterpret_cast<const ushort8_vec*>(src + c);
    }
}
"""


class _RMS128Args(ctypes.Structure):
    _fields_ = [
        ("X", ctypes.c_void_p),
        ("Gamma", ctypes.c_void_p),
        ("Out", ctypes.c_void_p),
        ("L", ctypes.c_int),
        ("H", ctypes.c_int),
        ("stride_l", ctypes.c_longlong),
        ("stride_h", ctypes.c_longlong),
        ("eps", ctypes.c_float),
    ]


class _RMSNormActArgs(ctypes.Structure):
    _fields_ = [
        ("X", ctypes.c_void_p),
        ("Gamma", ctypes.c_void_p),
        ("Out", ctypes.c_void_p),
        ("C", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("apply_silu", ctypes.c_int),
    ]


class _LayerNorm1536Args(ctypes.Structure):
    _fields_ = [
        ("X", ctypes.c_void_p),
        ("Weight", ctypes.c_void_p),
        ("Bias", ctypes.c_void_p),
        ("Out", ctypes.c_void_p),
        ("eps", ctypes.c_float),
    ]


class _RopeQKArgs(ctypes.Structure):
    _fields_ = [
        ("Q", ctypes.c_void_p),
        ("K", ctypes.c_void_p),
        ("Cos", ctypes.c_void_p),
        ("Sin", ctypes.c_void_p),
        ("L", ctypes.c_int),
        ("H", ctypes.c_int),
        ("D", ctypes.c_int),
        ("rot_dim", ctypes.c_int),
    ]


class _FP8DequantArgs(ctypes.Structure):
    _fields_ = [
        ("Src_u32", ctypes.c_void_p),
        ("Lut256", ctypes.c_void_p),
        ("Dst_u16x4", ctypes.c_void_p),
        ("n_quads", ctypes.c_longlong),
    ]


class _QKVWinArgs(ctypes.Structure):
    _fields_ = [
        ("QKV", ctypes.c_void_p),
        ("Wq", ctypes.c_void_p),
        ("Wk", ctypes.c_void_p),
        ("CosSin", ctypes.c_void_p),
        ("Q_win", ctypes.c_void_p),
        ("K_win", ctypes.c_void_p),
        ("V_win", ctypes.c_void_p),
        ("f", ctypes.c_int),
        ("h", ctypes.c_int),
        ("w", ctypes.c_int),
        ("eps", ctypes.c_float),
    ]


class _WinRevArgs(ctypes.Structure):
    _fields_ = [
        ("X_win", ctypes.c_void_p),
        ("Out", ctypes.c_void_p),
        ("f", ctypes.c_int),
        ("h", ctypes.c_int),
        ("w", ctypes.c_int),
    ]


class _Gather3x3Args(ctypes.Structure):
    _fields_ = [
        ("Seq_nhwc", ctypes.c_void_p),
        ("Col_out", ctypes.c_void_p),
        ("H", ctypes.c_int),
        ("W", ctypes.c_int),
        ("C_in", ctypes.c_int),
        ("kt", ctypes.c_int),
    ]


_MOD = HipModuleCache(
    module_name="rdna3_fused_dit_ops",
    source=_HIP_FUSED_DIT_SRC,
    kernel_names=(
        "fused_rmsnorm_d128_strided_bf16_rdna3",
        "fused_rmsnorm_act_bf16_rdna3",
        "fused_layernorm_affine_1536_bf16_rdna3",
        "fused_rope_qk_nhd_inplace_bf16_rdna3",
        "fast_fp8_e4m3fn_to_bf16_rdna3",
        "fused_qkv_rmsnorm_rope_winpart_1536_bf16_rdna3",
        "fused_winrev_1536_bf16_rdna3",
        "gather_3x3_replicate_nhwc_bf16_rdna3",
    ),
)

_FP8_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_fp8_lut(device: torch.device) -> torch.Tensor:
    lut = _FP8_LUT_CACHE.get(device)
    if lut is None:
        u8 = torch.arange(256, dtype=torch.uint8, device=device)
        bf16 = u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
        lut = bf16.view(torch.uint16).contiguous()
        _FP8_LUT_CACHE[device] = lut
    return lut


def rmsnorm_d128_bf16(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Single-pass Wave32 RMSNorm for `(L, H, 128)` tensors, reading directly from strided
    QKV `unbind()` views without calling `.contiguous()`.
    """
    assert x.ndim == 3 and x.shape[2] == 128, f"Expected (L, H, 128), got {tuple(x.shape)}"
    L, H, _ = x.shape
    use_hip = (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(2) == 1
        and is_rdna3_wmma_supported(x.device.index or 0)
    )
    if not use_hip:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.float()
        return y.to(x.dtype).contiguous()

    out = torch.empty((L, H, 128), dtype=torch.bfloat16, device=x.device)
    w_ptr = 0
    if weight is not None:
        w_bf16 = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
        w_ptr = w_bf16.data_ptr()
    args = _RMS128Args(
        X=x.data_ptr(),
        Gamma=w_ptr,
        Out=out.data_ptr(),
        L=L,
        H=H,
        stride_l=x.stride(0),
        stride_h=x.stride(1),
        eps=float(eps),
    )
    _MOD.launch(
        "fused_rmsnorm_d128_strided_bf16_rdna3",
        grid=((L * H + 3) // 4, 1, 1),
        block=(128, 1, 1),
        args_struct=args,
        device=x.device,
    )
    return out


def rmsnorm_act_bf16(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    apply_silu: bool = False,
) -> torch.Tensor:
    """Single-pass vectorized BF16 RMSNorm + optional fused SiLU for any last-dim `C % 8 == 0`."""
    C = x.shape[-1]
    use_hip = (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and (C % 8 == 0)
        and is_rdna3_wmma_supported(x.device.index or 0)
    )
    if not use_hip:
        xf = x.float()
        normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
        y = (normed.float() * gamma.reshape(C).float()).to(x.dtype)
        return F.silu(y) if apply_silu else y

    x_c = x if x.is_contiguous() else x.contiguous()
    g_c = gamma.reshape(C)
    if g_c.dtype != torch.bfloat16 or not g_c.is_contiguous():
        g_c = g_c.to(torch.bfloat16).contiguous()
    out = torch.empty_like(x_c)
    rows = x_c.numel() // C
    args = _RMSNormActArgs(x_c.data_ptr(), g_c.data_ptr(), out.data_ptr(), C, float(eps), 1 if apply_silu else 0)
    _MOD.launch(
        "fused_rmsnorm_act_bf16_rdna3",
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=x_c.device,
    )
    return out


def layernorm_1536_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass fused affine LayerNorm for hidden dimension 1536."""
    assert x.shape[-1] == 1536, f"Expected last dim 1536, got {x.shape[-1]}"
    use_hip = (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and is_rdna3_wmma_supported(x.device.index or 0)
    )
    if not use_hip:
        return F.layer_norm(
            x.float(), (1536,), weight.float(), bias.float(), eps
        ).to(x.dtype)

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    b_c = bias if (bias.dtype == torch.bfloat16 and bias.is_contiguous()) else bias.to(torch.bfloat16).contiguous()
    out = torch.empty_like(x_c)
    rows = x_c.numel() // 1536
    args = _LayerNorm1536Args(x_c.data_ptr(), w_c.data_ptr(), b_c.data_ptr(), out.data_ptr(), float(eps))
    _MOD.launch(
        "fused_layernorm_affine_1536_bf16_rdna3",
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=x_c.device,
    )
    return out


def rope_qk_inplace_bf16(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos_f32: torch.Tensor,
    sin_f32: torch.Tensor,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    In-place interleaved 3D RoPE on contiguous `(L, H, D)` BF16 `q` (and optional `k`),
    supporting partial rotation (`rot_dim <= D <= 128`).
    """
    L, H, D = q.shape
    if cos_f32.ndim != 2 or cos_f32.shape[0] != L or sin_f32.shape != cos_f32.shape:
        raise ValueError(
            f"cos_f32 and sin_f32 must have shape ({L}, rot_dim), got {tuple(cos_f32.shape)} and {tuple(sin_f32.shape)}"
        )
    rot_dim = cos_f32.shape[-1]
    if rot_dim <= 0 or rot_dim > D or (rot_dim % 2 != 0):
        raise ValueError(f"Invalid rot_dim={rot_dim} for head_dim D={D}")
    use_hip = (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and D <= 128
        and (k is None or (k.is_contiguous() and k.dtype == torch.bfloat16 and k.shape == q.shape))
        and is_rdna3_wmma_supported(q.device.index or 0)
    )
    if not use_hip:
        c = cos_f32.float().unsqueeze(1)  # [L, 1, rot_dim]
        s = sin_f32.float().unsqueeze(1)
        for t in (q, k):
            if t is None:
                continue
            tf = t[..., :rot_dim].float()
            t0 = tf[..., 0::2]
            t1 = tf[..., 1::2]
            c0, c1 = c[..., 0::2], c[..., 1::2]
            s0, s1 = s[..., 0::2], s[..., 1::2]
            out_rot = torch.empty_like(tf)
            out_rot[..., 0::2] = t0 * c0 - t1 * s0
            out_rot[..., 1::2] = t1 * c1 + t0 * s1
            t[..., :rot_dim].copy_(out_rot.to(t.dtype))
        return q, k

    c_c = cos_f32 if (cos_f32.dtype == torch.float32 and cos_f32.is_contiguous()) else cos_f32.float().contiguous()
    s_c = sin_f32 if (sin_f32.dtype == torch.float32 and sin_f32.is_contiguous()) else sin_f32.float().contiguous()
    args = _RopeQKArgs(
        Q=q.data_ptr(),
        K=k.data_ptr() if k is not None else 0,
        Cos=c_c.data_ptr(),
        Sin=s_c.data_ptr(),
        L=L,
        H=H,
        D=D,
        rot_dim=rot_dim,
    )
    _MOD.launch(
        "fused_rope_qk_nhd_inplace_bf16_rdna3",
        grid=(L, H, 1),
        block=(64, 1, 1),
        args_struct=args,
        device=q.device,
    )
    return q, k


def fp8_e4m3fn_to_bf16(w_fp8: torch.Tensor) -> torch.Tensor:
    """Bit-exact 256-entry LDS LUT FP8-e4m3fn -> BF16 dequantizer (~650 GB/s on RX 7900 XT)."""
    n = w_fp8.numel()
    use_hip = (
        w_fp8.is_cuda
        and w_fp8.dtype == torch.float8_e4m3fn
        and w_fp8.is_contiguous()
        and (n & 3) == 0
        and is_rdna3_wmma_supported(w_fp8.device.index or 0)
    )
    if not use_hip:
        return w_fp8.to(torch.bfloat16)

    lut = _get_fp8_lut(w_fp8.device)
    out = torch.empty(w_fp8.shape, dtype=torch.bfloat16, device=w_fp8.device)
    n_quads = n >> 2
    gx = min((n_quads + 255) // 256, 8192)
    args = _FP8DequantArgs(
        Src_u32=w_fp8.data_ptr(),
        Lut256=lut.data_ptr(),
        Dst_u16x4=out.data_ptr(),
        n_quads=n_quads,
    )
    _MOD.launch(
        "fast_fp8_e4m3fn_to_bf16_rdna3",
        grid=(gx, 1, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=w_fp8.device,
    )
    return out


def fused_qkv_rmsnorm_rope_winpart_1536(
    qkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_sin_f32: torch.Tensor,
    f: int,
    h: int,
    w: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    5-in-1 fused QKV split + RMSNorm(Q, K) + 3D RoPE(Q, K) + WindowPartition3D(window=(2, 8, 8))
    for hidden dim 1536 (12 heads x 128 head_dim).
    """
    B, L, D3 = qkv.shape
    assert D3 == 4608 and L == f * h * w and (f % 2 == 0) and (h % 8 == 0) and (w % 8 == 0)
    if cos_sin_f32.ndim < 2 or cos_sin_f32.shape[0] != L or cos_sin_f32.numel() != L * 128:
        raise ValueError(
            f"cos_sin_f32 must have shape ({L}, 64, 2) or ({L}, 128) (128 floats/token), "
            f"got {tuple(cos_sin_f32.shape)} (possible upstream RoPE table truncation past 1024 latent frames)"
        )
    if wq.numel() != 1536 or wk.numel() != 1536:
        raise ValueError(f"wq and wk must each have 1536 elements, got {wq.numel()} and {wk.numel()}")
    num_wins = B * (f // 2) * (h // 8) * (w // 8)

    use_hip = (
        qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and is_rdna3_wmma_supported(qkv.device.index or 0)
    )
    if not use_hip:
        q, k, v = qkv.chunk(3, dim=-1)
        q = rmsnorm_act_bf16(q, wq, eps=eps, apply_silu=False)
        k = rmsnorm_act_bf16(k, wk, eps=eps, apply_silu=False)
        cs = cos_sin_f32.view(1, L, 1, 64, 2)
        c, s = cs[..., 0], cs[..., 1]

        def _apply_complex(t: torch.Tensor) -> torch.Tensor:
            tf = t.view(B, L, 12, 64, 2).float()
            r0 = tf[..., 0] * c - tf[..., 1] * s
            r1 = tf[..., 0] * s + tf[..., 1] * c
            return torch.stack([r0, r1], dim=-1).view(B, L, 1536).to(t.dtype)

        q, k = _apply_complex(q), _apply_complex(k)

        def _winpart(t: torch.Tensor) -> torch.Tensor:
            return (
                t.view(B, f // 2, 2, h // 8, 8, w // 8, 8, 1536)
                .permute(0, 1, 3, 5, 2, 4, 6, 7)
                .reshape(num_wins, 128, 1536)
                .contiguous()
            )

        return _winpart(q), _winpart(k), _winpart(v)

    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    wq_c = wq if (wq.dtype == torch.bfloat16 and wq.is_contiguous()) else wq.to(torch.bfloat16).contiguous()
    wk_c = wk if (wk.dtype == torch.bfloat16 and wk.is_contiguous()) else wk.to(torch.bfloat16).contiguous()
    cs_c = cos_sin_f32 if (cos_sin_f32.dtype == torch.float32 and cos_sin_f32.is_contiguous()) else cos_sin_f32.float().contiguous()

    q_win = torch.empty((num_wins, 128, 1536), device=qkv_c.device, dtype=torch.bfloat16)
    k_win = torch.empty((num_wins, 128, 1536), device=qkv_c.device, dtype=torch.bfloat16)
    v_win = torch.empty((num_wins, 128, 1536), device=qkv_c.device, dtype=torch.bfloat16)

    args = _QKVWinArgs(
        qkv_c.data_ptr(), wq_c.data_ptr(), wk_c.data_ptr(), cs_c.data_ptr(),
        q_win.data_ptr(), k_win.data_ptr(), v_win.data_ptr(), f, h, w, float(eps),
    )
    _MOD.launch(
        "fused_qkv_rmsnorm_rope_winpart_1536_bf16_rdna3",
        grid=(B * L, 1, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=qkv_c.device,
    )
    return q_win, k_win, v_win


def fused_winrev_1536(
    x_win: torch.Tensor,
    B: int,
    f: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """Vectorized inverse of `WindowPartition3D(window=(2, 8, 8))` for hidden dim 1536."""
    use_hip = (
        x_win.is_cuda
        and x_win.dtype == torch.bfloat16
        and is_rdna3_wmma_supported(x_win.device.index or 0)
    )
    if not use_hip:
        return (
            x_win.view(B, f // 2, h // 8, w // 8, 2, 8, 8, 1536)
            .permute(0, 1, 4, 2, 5, 3, 6, 7)
            .reshape(B, f * h * w, 1536)
            .contiguous()
        )

    x_c = x_win if x_win.is_contiguous() else x_win.contiguous()
    out = torch.empty((B, f * h * w, 1536), device=x_c.device, dtype=torch.bfloat16)
    args = _WinRevArgs(x_c.data_ptr(), out.data_ptr(), f, h, w)
    _MOD.launch(
        "fused_winrev_1536_bf16_rdna3",
        grid=(B * f * h * w, 1, 1),
        block=(192, 1, 1),
        args_struct=args,
        device=x_c.device,
    )
    return out


def gather_3x3_replicate_nhwc_bf16(
    seq_nhwc: torch.Tensor,
    kt: int,
    t_out: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Vectorized 128-bit 3x3 replicate-clamped spatial gather at temporal tap `kt` with temporal stride 2.
    Input: `seq_nhwc` `[T_pad, H, W, C_in]`.
    Output: `[T_out * H * W, 9 * C_in]` ready for rocBLAS GEMM.
    """
    T_pad, H, W, C_in = seq_nhwc.shape
    if t_out is None:
        t_out = (T_pad - 4) // 2 + 1
    M = t_out * H * W
    use_hip = (
        seq_nhwc.is_cuda
        and seq_nhwc.dtype == torch.bfloat16
        and (C_in % 8 == 0)
        and is_rdna3_wmma_supported(seq_nhwc.device.index or 0)
    )
    if not use_hip:
        frames = seq_nhwc[kt : kt + 2 * t_out : 2]  # [t_out, H, W, C_in]
        x_nchw = frames.permute(0, 3, 1, 2).contiguous()
        x_pad = F.pad(x_nchw, (1, 1, 1, 1), mode="replicate")
        taps = []
        for dy in range(3):
            for dx in range(3):
                taps.append(x_pad[:, :, dy : dy + H, dx : dx + W].permute(0, 2, 3, 1))
        col = torch.cat(taps, dim=-1).reshape(M, 9 * C_in).contiguous()
        if out is not None:
            out.copy_(col)
            return out
        return col

    seq_c = seq_nhwc if seq_nhwc.is_contiguous() else seq_nhwc.contiguous()
    col_buf = out if out is not None else torch.empty((M, 9 * C_in), device=seq_c.device, dtype=torch.bfloat16)
    args = _Gather3x3Args(seq_c.data_ptr(), col_buf.data_ptr(), H, W, C_in, int(kt))
    _MOD.launch(
        "gather_3x3_replicate_nhwc_bf16_rdna3",
        grid=(M, 9, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=seq_c.device,
    )
    return col_buf
