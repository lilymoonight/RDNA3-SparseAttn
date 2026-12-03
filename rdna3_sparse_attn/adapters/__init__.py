"""
Decoupled runtime adapters that attach RDNA3-SparseAttn kernels onto external DiT / VSR models
without modifying or vendoring upstream third-party source files.
"""

from .flashvsr import (
    clone_kv_window,
    enable_flashvsr_rdna3_ops,
    extend_wan_rope_freqs,
    flashvsr_block_sparse_attention,
    patch_flashvsr_lq_proj,
    patch_flashvsr_tcdecoder,
)
from .seedvr2 import (
    enable_seedvr2_rdna3_ops,
    patch_seedvr2_dit,
    patch_seedvr2_na,
    patch_seedvr2_vae,
)

__all__ = [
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
