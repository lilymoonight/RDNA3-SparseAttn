"""
Deterministic RDNA3 Wave32 WMMA Block-Sparse FlashAttention & Exact 4-Pass Radix TopK.

Features:
  1. `block_sparse_attn_bf16`:
     Zero-copy BSHD (B, S, H*128) or BHSD (B, H, S, 128) deterministic BF16 FlashAttention-2
     with 128x128 block-level sparsity mask skipping (FP32 online softmax & WMMA accumulators).
     Automatically falls back to exact PyTorch SDPA when run on non-RDNA3 GPUs or CPU.
  2. `dense_flash_attn_bf16`:
     Same zero-copy Wave32 WMMA FlashAttention kernel with `block_mask=None` (ideal for Cross-Attention).
  3. `exact_radix_topk_gt_mask`:
     100% bit-exact IEEE-754 4-pass 256-bin MSD radix selection replacing PyTorch ROCm's slow
     large-k `torch.topk` (~180 ms/layer -> ~0.04 ms/layer on RX 7900 XT).
  4. `block_sparse_attn_func`:
     Convenience drop-in compatibility wrapper for `(B, H, Sq, D)` / varlen callers migrating
     from CUDA-only `block_sparse_attn`.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import sys
import types
from typing import Optional

import torch
import torch.nn.functional as F

from .runtime import HipModuleCache, is_rdna3_wmma_supported

_HIP_SPARSE_ATTN_SRC = rb"""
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

__device__ __forceinline__ unsigned short f32_to_u16_bf16(float f) {
    union { __bf16 b; unsigned short u; } c;
    c.b = (__bf16)f;
    return c.u;
}

/*
 * 1. Zero-Copy BSHD Deterministic BF16 FlashAttention-2 (Block-Sparse & Dense)
 *    - Head dim D = 128, Wave32 WMMA (16x16x16 BF16 -> FP32 accumulate)
 *    - Block size: 128x128 tokens per block_mask bit (each CTA handles 64 Q rows)
 *    - block_mask: [B, H, Bq, Bk] uint8/bool, or nullptr for dense attention
 */
extern "C" __global__ __launch_bounds__(128, 2)
void bshd_flash_attn_bf16_d128_rdna3(
    const unsigned short* __restrict__ Q_bshd,
    const unsigned short* __restrict__ K_bshd,
    const unsigned short* __restrict__ V_bshd,
    const unsigned char*  __restrict__ block_mask,
    unsigned short*       __restrict__ Out_bshd,
    int H,
    int Sq,
    int Sk,
    int Bq,
    int Bk,
    float scale
) {
    alignas(16) __shared__ unsigned short s_K[32][136];
    alignas(16) __shared__ unsigned short s_VT[128][40];
    alignas(16) __shared__ unsigned short s_P[4][16][40];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int idx  = lane & 15;
    const int sub  = lane >> 4;

    const int qb = blockIdx.x >> 1;
    const int q_half = blockIdx.x & 1;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int q_cta_base = qb * 128 + q_half * 64;
    if (q_cta_base >= Sq) return;

    const size_t hd_stride = (size_t)H * 128;
    const unsigned short* Q_base = Q_bshd + (size_t)b * (size_t)Sq * hd_stride + (size_t)h * 128;
    const unsigned short* K_base = K_bshd + (size_t)b * (size_t)Sk * hd_stride + (size_t)h * 128;
    const unsigned short* V_base = V_bshd + (size_t)b * (size_t)Sk * hd_stride + (size_t)h * 128;
    unsigned short* Out_base     = Out_bshd + (size_t)b * (size_t)Sq * hd_stride + (size_t)h * 128;

    const unsigned char* mask_row = (block_mask != nullptr)
        ? (block_mask + (((size_t)b * (size_t)H + (size_t)h) * (size_t)Bq + (size_t)qb) * (size_t)Bk)
        : nullptr;

    bf16x16 q_frag[8];
    const int q_lane_row = q_cta_base + wave * 16 + idx;
    if (q_lane_row < Sq) {
        const unsigned short* q_ptr = Q_base + (size_t)q_lane_row * hd_stride;
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            ushort8_vec qv0 = *reinterpret_cast<const ushort8_vec*>(q_ptr + dc * 16);
            ushort8_vec qv1 = *reinterpret_cast<const ushort8_vec*>(q_ptr + dc * 16 + 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_frag[dc][j]     = u16_to_bf16(qv0.v[j]);
                q_frag[dc][8 + j] = u16_to_bf16(qv1.v[j]);
            }
        }
    } else {
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_frag[dc][j] = u16_to_bf16(0);
        }
    }

    fp32x8 o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = (fp32x8){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_prev[8];
    float l_prev[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_prev[i] = -1e30f;
        l_prev[i] = 0.0f;
    }

    const int num_kb = (block_mask != nullptr) ? Bk : ((Sk + 127) / 128);

    for (int kb = 0; kb < num_kb; ++kb) {
        if (mask_row != nullptr && !mask_row[kb]) continue;
        const int kv_block_base = kb * 128;

        for (int n_off = 0; n_off < 128; n_off += 32) {
            const int kv_base = kv_block_base + n_off;
            if (kv_base >= Sk) break;

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int vec_id = tid + it * 128;
                int r = vec_id >> 4;
                int c = (vec_id & 15) << 3;
                int kr = kv_base + r;
                if (kr < Sk) {
                    ushort8_vec k_vec = *reinterpret_cast<const ushort8_vec*>(K_base + (size_t)kr * hd_stride + c);
                    ushort8_vec v_vec = *reinterpret_cast<const ushort8_vec*>(V_base + (size_t)kr * hd_stride + c);
                    *reinterpret_cast<ushort8_vec*>(&s_K[r][c]) = k_vec;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_VT[c + j][r] = v_vec.v[j];
                } else {
                    ushort8_vec zv = {0, 0, 0, 0, 0, 0, 0, 0};
                    *reinterpret_cast<ushort8_vec*>(&s_K[r][c]) = zv;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_VT[c + j][r] = 0;
                }
            }
            __syncthreads();

            fp32x8 s_frag0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            fp32x8 s_frag1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                bf16x16 k_frag0, k_frag1;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    k_frag0[j] = u16_to_bf16(s_K[idx][dc * 16 + j]);
                    k_frag1[j] = u16_to_bf16(s_K[16 + idx][dc * 16 + j]);
                }
                s_frag0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag0, s_frag0);
                s_frag1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag1, s_frag1);
            }

            const bool valid_k0 = (kv_base + idx < Sk);
            const bool valid_k1 = (kv_base + 16 + idx < Sk);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r_in_wave = (i << 1) | sub;
                int q_pos = q_cta_base + wave * 16 + r_in_wave;
                float v0 = (valid_k0 && q_pos < Sq) ? (s_frag0[i] * scale) : -1e30f;
                float v1 = (valid_k1 && q_pos < Sq) ? (s_frag1[i] * scale) : -1e30f;

                float local_max = fmaxf(v0, v1);
                local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
                local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
                local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
                local_max = fmaxf(local_max, __shfl_xor(local_max, 1));

                float p0 = 0.0f, p1 = 0.0f;
                if (local_max > -1e25f) {
                    float m_new = fmaxf(m_prev[i], local_max);
                    float alpha = (m_prev[i] > -1e25f) ? __expf(m_prev[i] - m_new) : 0.0f;
                    p0 = (v0 > -1e25f) ? __expf(v0 - m_new) : 0.0f;
                    p1 = (v1 > -1e25f) ? __expf(v1 - m_new) : 0.0f;

                    float p_sum = p0 + p1;
                    p_sum += __shfl_xor(p_sum, 8);
                    p_sum += __shfl_xor(p_sum, 4);
                    p_sum += __shfl_xor(p_sum, 2);
                    p_sum += __shfl_xor(p_sum, 1);

                    l_prev[i] = l_prev[i] * alpha + p_sum;
                    m_prev[i] = m_new;

                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) o_acc[dc][i] *= alpha;
                }
                s_P[wave][r_in_wave][idx]      = f32_to_u16_bf16(p0);
                s_P[wave][r_in_wave][16 + idx] = f32_to_u16_bf16(p1);
            }
            __builtin_amdgcn_wave_barrier();

            bf16x16 p_frag0, p_frag1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                p_frag0[j] = u16_to_bf16(s_P[wave][idx][j]);
                p_frag1[j] = u16_to_bf16(s_P[wave][idx][16 + j]);
            }

            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                int d_col = dc * 16 + idx;
                bf16x16 v_frag0, v_frag1;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    v_frag0[j] = u16_to_bf16(s_VT[d_col][j]);
                    v_frag1[j] = u16_to_bf16(s_VT[d_col][16 + j]);
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag0, v_frag0, o_acc[dc]);
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag1, v_frag1, o_acc[dc]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r_in_wave = (i << 1) | sub;
        int q_pos = q_cta_base + wave * 16 + r_in_wave;
        if (q_pos < Sq) {
            float inv_l = (l_prev[i] > 0.0f) ? (1.0f / l_prev[i]) : 0.0f;
            unsigned short* o_row = Out_base + (size_t)q_pos * hd_stride;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                o_row[dc * 16 + idx] = f32_to_u16_bf16(o_acc[dc][i] * inv_l);
            }
        }
    }
}

__device__ __forceinline__ unsigned int f32_to_ord_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    union { float f; unsigned int u; } c;
    c.f = f;
    unsigned int mask = (unsigned int)((int)c.u >> 31) | 0x80000000u;
    return c.u ^ mask;
}

__device__ __forceinline__ float ord_u32_to_f32(unsigned int u) {
    unsigned int mask = ((u >> 31) - 1u) | 0x80000000u;
    union { unsigned int u; float f; } c;
    c.u = u ^ mask;
    return c.f;
}

/*
 * 2. Exact 4-Pass 256-Bin IEEE-754 MSD Radix-Select + Threshold Mask
 *    100% bit-exact equivalent to:
 *      thresh = torch.topk(flat, k=k_idx + 1, dim=1, largest=True).values[:, -1:]
 *      mask   = (flat > thresh)
 */
extern "C" __global__ __launch_bounds__(256)
void exact_radix_topk_gt_mask_f32(
    const float*   __restrict__ Flat,
    unsigned char* __restrict__ Out_mask,
    int N,
    int k_idx
) {
    __shared__ int s_hist[256];
    __shared__ unsigned int s_state[3];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_ptr = Flat + (size_t)row * (size_t)N;
    unsigned char* out_ptr = Out_mask + (size_t)row * (size_t)N;

    if (tid == 0) {
        s_state[0] = 0u;
        s_state[1] = 0u;
        s_state[2] = (unsigned int)k_idx;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - (pass << 3);
        s_hist[tid] = 0;
        __syncthreads();

        const unsigned int pref = s_state[0];
        const unsigned int msk  = s_state[1];
        for (int i = tid; i < N; i += 256) {
            unsigned int u = f32_to_ord_u32(row_ptr[i]);
            if ((u & msk) == pref) {
                atomicAdd(&s_hist[(u >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            unsigned int rem = s_state[2];
            int cum = 0;
            unsigned int chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int cnt = s_hist[b];
                if (cum + cnt > (int)rem) {
                    chosen = (unsigned int)b;
                    s_state[2] = rem - (unsigned int)cum;
                    break;
                }
                cum += cnt;
            }
            s_state[0] = pref | (chosen << shift);
            s_state[1] = msk  | (255u << shift);
        }
        __syncthreads();
    }

    const float thresh = ord_u32_to_f32(s_state[0]);
    for (int i = tid; i < N; i += 256) {
        out_ptr[i] = (row_ptr[i] > thresh) ? 1 : 0;
    }
}
"""


class _BSHDFlashArgs(ctypes.Structure):
    _fields_ = [
        ("Q", ctypes.c_void_p),
        ("K", ctypes.c_void_p),
        ("V", ctypes.c_void_p),
        ("mask", ctypes.c_void_p),
        ("Out", ctypes.c_void_p),
        ("H", ctypes.c_int),
        ("Sq", ctypes.c_int),
        ("Sk", ctypes.c_int),
        ("Bq", ctypes.c_int),
        ("Bk", ctypes.c_int),
        ("scale", ctypes.c_float),
    ]


class _RadixTopKArgs(ctypes.Structure):
    _fields_ = [
        ("Flat", ctypes.c_void_p),
        ("Out_mask", ctypes.c_void_p),
        ("N", ctypes.c_int),
        ("k_idx", ctypes.c_int),
    ]


_MOD = HipModuleCache(
    module_name="rdna3_sparse_attn_core",
    source=_HIP_SPARSE_ATTN_SRC,
    kernel_names=("bshd_flash_attn_bf16_d128_rdna3", "exact_radix_topk_gt_mask_f32"),
)


def _sdpa_block_sparse_fallback(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    num_heads: int,
    block_mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Reference PyTorch SDPA fallback for CPU or non-RDNA3 GPUs."""
    B, Sq, HD = q_bshd.shape
    Sk = k_bshd.shape[1]
    D = HD // num_heads
    q = q_bshd.view(B, Sq, num_heads, D).transpose(1, 2)
    k = k_bshd.view(B, Sk, num_heads, D).transpose(1, 2)
    v = v_bshd.view(B, Sk, num_heads, D).transpose(1, 2)

    if block_mask is None:
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
    else:
        # Expand 128x128 block mask -> token mask [B, H, Sq, Sk]
        # Safe chunking along Q blocks to avoid allocating multi-GB masks on long sequences
        out = torch.empty_like(q)
        Bq = block_mask.shape[2]
        Bk = block_mask.shape[3]
        for qb in range(Bq):
            q0 = qb * 128
            q1 = min(Sq, q0 + 128)
            if q0 >= Sq:
                break
            row_mask = block_mask[:, :, qb : qb + 1, :Bk].bool()  # [B, H, 1, Bk]
            tok_mask = row_mask.repeat_interleave(128, dim=-1)[..., :Sk]  # [B, H, 1, Sk]
            tok_mask = tok_mask.expand(B, num_heads, q1 - q0, Sk)
            # Zero out rows where all KV blocks are masked so softmax never yields NaN
            any_valid = tok_mask.any(dim=-1, keepdim=True)
            safe_mask = tok_mask | (~any_valid)
            o_sub = F.scaled_dot_product_attention(q[:, :, q0:q1, :], k, v, attn_mask=safe_mask, scale=scale)
            out[:, :, q0:q1, :] = torch.where(any_valid, o_sub, torch.zeros_like(o_sub))

    return out.transpose(1, 2).reshape(B, Sq, HD).contiguous()


def block_sparse_attn_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: Optional[int] = None,
    block_mask: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    layout: str = "bshd",
) -> torch.Tensor:
    """
    Deterministic RDNA3 Wave32 WMMA Block-Sparse FlashAttention-2 (head_dim=128, 128x128 block mask).

    Args:
        q, k, v:
            - If `layout="bshd"` (zero-copy fast path): shape `[B, S, H * 128]` or `[B, S, H, 128]`.
            - If `layout="bhsd"`: shape `[B, H, S, 128]`.
        num_heads: Required only when passing 3D `[B, S, H*128]` tensors.
        block_mask: Optional `[B, H, ceil(Sq/128), ceil(Sk/128)]` bool/uint8 mask (`1`=attend, `0`=skip).
                    Pass `None` for dense FlashAttention-2 (e.g., Cross-Attention).
        softmax_scale: Defaults to `1 / sqrt(128)`.
        layout: `"bshd"` (recommended zero-copy) or `"bhsd"`.

    Returns:
        Attention output tensor with the exact same shape and dtype as `q`.
    """
    orig_shape = q.shape
    orig_dtype = q.dtype

    if layout == "bhsd":
        assert q.ndim == 4, "layout='bhsd' requires 4D [B, H, S, D] tensors"
        B, H, Sq, D = q.shape
        Sk = k.shape[2]
        q_3d = q.transpose(1, 2).reshape(B, Sq, H * D).contiguous()
        k_3d = k.transpose(1, 2).reshape(B, Sk, H * D).contiguous()
        v_3d = v.transpose(1, 2).reshape(B, Sk, H * D).contiguous()
    elif layout == "bshd":
        if q.ndim == 4:
            B, Sq, H, D = q.shape
            Sk = k.shape[1]
            q_3d = q.reshape(B, Sq, H * D)
            k_3d = k.reshape(B, Sk, H * D)
            v_3d = v.reshape(B, Sk, H * D)
        elif q.ndim == 3:
            assert num_heads is not None, "num_heads is required for 3D [B, S, H*D] tensors"
            B, Sq, HD = q.shape
            H = num_heads
            D = HD // H
            Sk = k.shape[1]
            q_3d, k_3d, v_3d = q, k, v
        else:
            raise ValueError(f"Expected 3D or 4D tensor for layout='bshd', got {q.ndim}D")
    else:
        raise ValueError(f"Unsupported layout='{layout}', expected 'bshd' or 'bhsd'")

    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(float(D)))

    use_hip = (
        q_3d.is_cuda
        and D == 128
        and is_rdna3_wmma_supported(q_3d.device.index or 0)
    )
    if not use_hip:
        out_3d = _sdpa_block_sparse_fallback(q_3d, k_3d, v_3d, H, block_mask, scale)
    else:
        q_c = q_3d.to(torch.bfloat16).contiguous() if (q_3d.dtype != torch.bfloat16 or not q_3d.is_contiguous()) else q_3d
        k_c = k_3d.to(torch.bfloat16).contiguous() if (k_3d.dtype != torch.bfloat16 or not k_3d.is_contiguous()) else k_3d
        v_c = v_3d.to(torch.bfloat16).contiguous() if (v_3d.dtype != torch.bfloat16 or not v_3d.is_contiguous()) else v_3d
        out_3d = torch.empty_like(q_c)

        Bq = (Sq + 127) // 128
        if block_mask is not None:
            Bk = int(block_mask.shape[3])
            m_c = (
                block_mask
                if (block_mask.dtype in (torch.bool, torch.uint8) and block_mask.is_contiguous())
                else block_mask.to(torch.uint8).contiguous()
            )
            m_ptr = m_c.data_ptr()
        else:
            Bk = (Sk + 127) // 128
            m_ptr = 0

        args = _BSHDFlashArgs(
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), m_ptr, out_3d.data_ptr(),
            H, Sq, Sk, Bq, Bk, scale,
        )
        _MOD.launch(
            "bshd_flash_attn_bf16_d128_rdna3",
            grid=(Bq * 2, H, B),
            block=(128, 1, 1),
            args_struct=args,
            device=q_c.device,
        )
        if orig_dtype != torch.bfloat16:
            out_3d = out_3d.to(orig_dtype)

    if layout == "bhsd":
        return out_3d.view(B, Sq, H, D).transpose(1, 2).contiguous()
    return out_3d.view(orig_shape)


def dense_flash_attn_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    layout: str = "bshd",
) -> torch.Tensor:
    """Zero-copy deterministic RDNA3 Wave32 WMMA dense FlashAttention-2."""
    return block_sparse_attn_bf16(
        q, k, v, num_heads=num_heads, block_mask=None, softmax_scale=softmax_scale, layout=layout
    )


def exact_radix_topk_gt_mask(flat: torch.Tensor, k_idx: int) -> torch.Tensor:
    """
    100% bit-exact equivalent to:
        thresh = torch.topk(flat, k=k_idx + 1, dim=1, largest=True).values[:, -1:]
        mask   = (flat > thresh)

    Replaces PyTorch ROCm's slow large-k `torch.topk` (~180 ms -> ~0.04 ms on RX 7900 XT).
    Falls back cleanly to `torch.topk` on CPU or non-RDNA3 GPUs.
    """
    assert flat.ndim == 2, f"Expected 2D [rows, N] tensor, got {tuple(flat.shape)}"
    rows, N = flat.shape
    if k_idx <= 0:
        return torch.zeros((rows, N), device=flat.device, dtype=torch.bool)
    if k_idx >= N:
        return torch.ones((rows, N), device=flat.device, dtype=torch.bool)

    if not (flat.is_cuda and is_rdna3_wmma_supported(flat.device.index or 0)):
        f32 = flat.float()
        thresh = torch.topk(f32, k=k_idx + 1, dim=1, largest=True).values[:, -1:]
        return f32 > thresh

    f_c = flat if (flat.dtype == torch.float32 and flat.is_contiguous()) else flat.to(torch.float32).contiguous()
    out_mask = torch.empty((rows, N), device=flat.device, dtype=torch.bool)
    args = _RadixTopKArgs(f_c.data_ptr(), out_mask.data_ptr(), N, int(k_idx))
    _MOD.launch(
        "exact_radix_topk_gt_mask_f32",
        grid=(rows, 1, 1),
        block=(256, 1, 1),
        args_struct=args,
        device=flat.device,
    )
    return out_mask


def block_sparse_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *args,
    block_mask: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    **kwargs,
) -> torch.Tensor:
    """
    Dual-mode drop-in wrapper compatible with BOTH:
      1. Simple 4D `[B, H, S, 128]` calls:
           `block_sparse_attn_func(q, k, v, block_mask=mask, softmax_scale=None)`
      2. Upstream CUDA `block-sparse-attention` 3D packed varlen calls (`[(B*S), H, 128]`):
           `block_sparse_attn_func(q, k, v, cu_seqlens_q, cu_seqlens_k, head_mask_type,`
           `    streaming_info, base_blockmask, max_seqlen_q_, max_seqlen_k_, p_dropout,`
           `    deterministic=False, softmax_scale=None, is_causal=False, ...)`
    """
    # Mode 1: Simple 4D [B, H, S, D] call
    if q.ndim == 4:
        if args and block_mask is None:
            block_mask = args[0]
        if len(args) > 1 and softmax_scale is None:
            softmax_scale = args[1]
        return block_sparse_attn_bf16(
            q, k, v, block_mask=block_mask, softmax_scale=softmax_scale, layout="bhsd"
        )

    # Mode 2: Upstream CUDA block_sparse_attn packed varlen 3D [(B*S), H, D] call
    if q.ndim != 3:
        raise ValueError(f"Expected 3D [(B*S), H, D] or 4D [B, H, S, D] tensor, got {tuple(q.shape)}")

    if kwargs.get("is_causal", False):
        raise NotImplementedError("is_causal=True is not supported by RDNA3 block_sparse_attn_func.")
    if kwargs.get("return_attn_probs", False):
        raise NotImplementedError("return_attn_probs=True is not supported by RDNA3 block_sparse_attn_func.")

    cu_seqlens_q = args[0] if len(args) > 0 else kwargs.get("cu_seqlens_q")
    cu_seqlens_k = args[1] if len(args) > 1 else kwargs.get("cu_seqlens_k")
    head_mask_type = args[2] if len(args) > 2 else kwargs.get("head_mask_type")
    base_blockmask = args[4] if len(args) > 4 else kwargs.get("base_blockmask", block_mask)
    if softmax_scale is None:
        softmax_scale = kwargs.get("softmax_scale")

    total_q, H, D = q.shape
    total_k = k.shape[0]

    # Respect head_mask_type == 0 (dense heads) if mixed with sparse heads (1)
    eff_mask = base_blockmask
    if eff_mask is not None and head_mask_type is not None:
        hmt = head_mask_type
        if torch.is_tensor(hmt) and (hmt == 0).any():
            eff_mask = eff_mask.clone()
            eff_mask[:, hmt == 0, :, :] = 1

    # Fast B=1 path: zero host sync, zero copy!
    if cu_seqlens_q is None or cu_seqlens_q.numel() <= 2:
        q_bshd = q.reshape(1, total_q, H * D)
        k_bshd = k.reshape(1, total_k, H * D)
        v_bshd = v.reshape(1, total_k, H * D)
        out = block_sparse_attn_bf16(
            q_bshd, k_bshd, v_bshd,
            num_heads=H,
            block_mask=eff_mask,
            softmax_scale=softmax_scale,
            layout="bshd",
        )
        return out.view(total_q, H, D)

    # Multi-sequence varlen path (B > 1)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist() if cu_seqlens_k is not None else cu_q
    out_all = torch.empty_like(q)
    for b in range(len(cu_q) - 1):
        q0, q1 = int(cu_q[b]), int(cu_q[b + 1])
        k0, k1 = int(cu_k[b]), int(cu_k[b + 1])
        if q1 <= q0:
            continue
        bm = eff_mask[b : b + 1] if (eff_mask is not None and eff_mask.shape[0] > b) else eff_mask
        o_b = block_sparse_attn_bf16(
            q[q0:q1].reshape(1, q1 - q0, H * D),
            k[k0:k1].reshape(1, k1 - k0, H * D),
            v[k0:k1].reshape(1, k1 - k0, H * D),
            num_heads=H,
            block_mask=bm,
            softmax_scale=softmax_scale,
            layout="bshd",
        )
        out_all[q0:q1] = o_b.view(q1 - q0, H, D)
    return out_all


def install_block_sparse_attn_shim(force: bool = False) -> bool:
    """
    Register a lightweight `block_sparse_attn` drop-in module in `sys.modules` so unmodified
    upstream code doing `from block_sparse_attn import block_sparse_attn_func` runs on
    AMD RDNA3 Wave32 WMMA automatically.

    Returns True if the shim was installed, or False if a real `block_sparse_attn` package
    was already available and `force=False`.
    """
    existing = sys.modules.get("block_sparse_attn")
    if existing is not None:
        if getattr(existing, "__rdna3_sparse_attn_shim__", False):
            return True
        if not force:
            return False
    elif not force and importlib.util.find_spec("block_sparse_attn") is not None:
        return False

    shim = types.ModuleType("block_sparse_attn")
    shim.__doc__ = "RDNA3-SparseAttn drop-in shim for CUDA block_sparse_attn."
    shim.__rdna3_sparse_attn_shim__ = True  # type: ignore[attr-defined]
    shim.block_sparse_attn_func = block_sparse_attn_func  # type: ignore[attr-defined]
    shim.block_sparse_attn_bf16 = block_sparse_attn_bf16  # type: ignore[attr-defined]
    sys.modules["block_sparse_attn"] = shim
    return True
