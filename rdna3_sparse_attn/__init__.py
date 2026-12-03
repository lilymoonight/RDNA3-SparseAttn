"""
RDNA3-SparseAttn: Zero-build RDNA3 Wave32 WMMA Block-Sparse FlashAttention-2 & Fused DiT/VAE Kernels.
"""

from . import adapters
from .adapters import (
    clone_kv_window,
    enable_flashvsr_rdna3_ops,
    enable_seedvr2_rdna3_ops,
    extend_wan_rope_freqs,
    flashvsr_block_sparse_attention,
    patch_flashvsr_lq_proj,
    patch_flashvsr_tcdecoder,
    patch_seedvr2_dit,
    patch_seedvr2_na,
    patch_seedvr2_vae,
)
from .fused_dit_ops import (
    fp8_e4m3fn_to_bf16,
    fused_qkv_rmsnorm_rope_winpart_1536,
    fused_winrev_1536,
    gather_3x3_replicate_nhwc_bf16,
    layernorm_1536_bf16,
    rmsnorm_act_bf16,
    rmsnorm_d128_bf16,
    rope_qk_inplace_bf16,
)
from .runtime import (
    SUPPORTED_WMMA_ARCHES,
    HipModuleCache,
    get_rocm_arch,
    is_rdna3_wmma_supported,
    is_rocm_available,
)
from .sparse_attn import (
    block_sparse_attn_bf16,
    block_sparse_attn_func,
    dense_flash_attn_bf16,
    exact_radix_topk_gt_mask,
    install_block_sparse_attn_shim,
)
from .wddm_guard import (
    flush_phase_cache,
    get_torch_vram_gb,
    get_wddm_dedicated_vram_gb,
    recommend_safe_budget_gb,
)
from .wmma_conv import (
    conv2d_3x3_wmma_bf16,
    conv3d_2d_temporal_fallback,
    conv3d_3x3x3_wmma_bf16,
    pack_conv2d_3x3_c64,
    pack_conv3d_3x3x3_c64,
    unpack_conv2d_3x3_c64,
    unpack_conv3d_3x3x3_c64,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "adapters",
    "SUPPORTED_WMMA_ARCHES",
    "HipModuleCache",
    "is_rocm_available",
    "get_rocm_arch",
    "is_rdna3_wmma_supported",
    "block_sparse_attn_bf16",
    "dense_flash_attn_bf16",
    "block_sparse_attn_func",
    "install_block_sparse_attn_shim",
    "exact_radix_topk_gt_mask",
    "pack_conv2d_3x3_c64",
    "unpack_conv2d_3x3_c64",
    "conv2d_3x3_wmma_bf16",
    "pack_conv3d_3x3x3_c64",
    "unpack_conv3d_3x3x3_c64",
    "conv3d_3x3x3_wmma_bf16",
    "conv3d_2d_temporal_fallback",
    "rmsnorm_d128_bf16",
    "rmsnorm_act_bf16",
    "layernorm_1536_bf16",
    "rope_qk_inplace_bf16",
    "fp8_e4m3fn_to_bf16",
    "fused_qkv_rmsnorm_rope_winpart_1536",
    "fused_winrev_1536",
    "gather_3x3_replicate_nhwc_bf16",
    "get_wddm_dedicated_vram_gb",
    "get_torch_vram_gb",
    "flush_phase_cache",
    "recommend_safe_budget_gb",
    "enable_seedvr2_rdna3_ops",
    "patch_seedvr2_na",
    "patch_seedvr2_vae",
    "patch_seedvr2_dit",
    "enable_flashvsr_rdna3_ops",
    "extend_wan_rope_freqs",
    "patch_flashvsr_lq_proj",
    "patch_flashvsr_tcdecoder",
    "clone_kv_window",
    "flashvsr_block_sparse_attention",
]
