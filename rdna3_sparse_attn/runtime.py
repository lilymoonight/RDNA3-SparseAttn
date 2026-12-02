"""
Zero-build HIPRTC runtime compiler and HIP module loader for AMD ROCm (Windows & Linux).

Compiles embedded HIP C++ kernel sources directly to cached `.hsaco` binaries via the
`hiprtc` shared library bundled inside PyTorch ROCm (no MSVC, no WSL2, no Triton, no external
ROCm SDK toolchain required on Windows).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import torch

SUPPORTED_WMMA_ARCHES = ("gfx1100", "gfx1101", "gfx1102", "gfx1103")


def is_rocm_available() -> bool:
    """Return True if PyTorch is running on an AMD ROCm/HIP GPU."""
    return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()


def get_rocm_arch(device_index: int = 0) -> Optional[str]:
    """Return the normalized GCN architecture string (e.g. 'gfx1100'), or None if not ROCm."""
    if not is_rocm_available():
        return None
    try:
        raw = torch.cuda.get_device_properties(device_index).gcnArchName
        return raw.split(":")[0].strip().lower()
    except Exception:
        return None


def is_rdna3_wmma_supported(device_index: int = 0) -> bool:
    """Return True if the active GPU is an RDNA3 Wave32 WMMA-capable ROCm device."""
    arch = get_rocm_arch(device_index)
    if arch is None:
        return False
    if os.environ.get("RDNA3_SPARSE_ATTN_FORCE_ARCH"):
        return True
    return arch in SUPPORTED_WMMA_ARCHES


def get_cache_dir() -> Path:
    """Resolve a writable cache directory for compiled `.hsaco` binaries."""
    env_dir = os.environ.get("RDNA3_SPARSE_ATTN_CACHE_DIR")
    if env_dir:
        p = Path(env_dir)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
        p = base / "rdna3_sparse_attn" / "hip_cache"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        p = base / "rdna3_sparse_attn" / "hip_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _find_rocm_lib_dirs() -> list[Path]:
    """Locate directories containing hiprtc / amdhip64 shared libraries on Windows or Linux."""
    candidates: list[Path] = []
    # 1. PyTorch's own bundled ROCm SDK (Windows pip wheels: _rocm_sdk_core/bin; Linux: torch/lib)
    torch_dir = Path(torch.__file__).resolve().parent
    site_packages = torch_dir.parent
    for rel in (
        site_packages / "_rocm_sdk_core" / "bin",
        site_packages / "_rocm_sdk_core" / "lib",
        torch_dir / "lib",
        Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin",
    ):
        if rel.is_dir():
            candidates.append(rel)

    # 2. Standard system ROCm installation paths
    rocm_env = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if rocm_env:
        for sub in ("bin", "lib"):
            p = Path(rocm_env) / sub
            if p.is_dir():
                candidates.append(p)
    for sys_dir in (Path("/opt/rocm/lib"), Path("/opt/rocm/hip/lib")):
        if sys_dir.is_dir():
            candidates.append(sys_dir)
    return candidates


def _load_shared_lib(patterns: tuple[str, ...]) -> ctypes.CDLL:
    dirs = _find_rocm_lib_dirs()
    for d in dirs:
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass
        for pat in patterns:
            matches = sorted(d.glob(pat))
            if matches:
                return ctypes.CDLL(str(matches[0]))
    # Fallback to system loader lookup
    last_err: Optional[Exception] = None
    for pat in patterns:
        if "*" not in pat:
            try:
                return ctypes.CDLL(pat)
            except OSError as exc:
                last_err = exc
    raise RuntimeError(
        f"Unable to locate ROCm library matching {patterns}. Searched: {[str(d) for d in dirs]}"
    ) from last_err


def load_hip_runtime() -> ctypes.CDLL:
    """Load amdhip64 (Windows) or libamdhip64.so (Linux) with configured ctypes signatures."""
    patterns = ("amdhip64*.dll",) if os.name == "nt" else ("libamdhip64.so*", "libamdhip64.so")
    hip = _load_shared_lib(patterns)
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    hip.hipModuleLaunchKernel.restype = ctypes.c_int
    return hip


def compile_hiprtc_hsaco(src: bytes, module_name: str, arch: Optional[str] = None) -> Path:
    """Compile HIP source bytes to a disk-cached `.hsaco` binary using HIPRTC."""
    target_arch = arch or os.environ.get("RDNA3_SPARSE_ATTN_FORCE_ARCH") or get_rocm_arch() or "gfx1100"
    cache_dir = get_cache_dir()
    digest = hashlib.sha256(src + target_arch.encode("utf-8")).hexdigest()[:16]
    hsaco_path = cache_dir / f"{module_name}_{target_arch}_{digest}.hsaco"
    if hsaco_path.is_file() and hsaco_path.stat().st_size > 1024:
        return hsaco_path

    patterns = ("hiprtc0*.dll", "hiprtc*.dll") if os.name == "nt" else ("libhiprtc.so*", "libhiprtc.so")
    hiprtc = _load_shared_lib(patterns)

    prog = ctypes.c_void_p()
    fname = f"{module_name}.cu".encode("utf-8")
    if hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src, fname, 0, None, None) != 0:
        raise RuntimeError(f"hiprtcCreateProgram failed for {module_name}")

    opts = (ctypes.c_char_p * 2)(f"--offload-arch={target_arch}".encode("utf-8"), b"-O3")
    rc = hiprtc.hiprtcCompileProgram(prog, 2, opts)
    if rc != 0:
        sz = ctypes.c_size_t()
        hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(max(sz.value, 1))
        hiprtc.hiprtcGetProgramLog(prog, buf)
        hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(
            f"hiprtcCompileProgram({module_name}, {target_arch}) failed ({rc}):\n"
            f"{buf.value.decode('utf-8', 'replace')}"
        )

    csz = ctypes.c_size_t()
    hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(csz))
    code = ctypes.create_string_buffer(csz.value)
    hiprtc.hiprtcGetCode(prog, code)
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))

    tmp = hsaco_path.with_suffix(f".{os.getpid()}.tmp.hsaco")
    tmp.write_bytes(code.raw)
    tmp.replace(hsaco_path)
    return hsaco_path


def make_kernel_arg_ptrs(args_struct: ctypes.Structure):
    """Build the `void*[]` kernel parameter array expected by `hipModuleLaunchKernel`."""
    cls = type(args_struct)
    arr_t = ctypes.c_void_p * len(cls._fields_)
    return arr_t(
        *[
            ctypes.cast(ctypes.byref(args_struct, getattr(cls, name).offset), ctypes.c_void_p)
            for name, _ in cls._fields_
        ]
    )


class HipModuleCache:
    """Lazy HIP module + kernel function loader shared by kernel submodules."""

    def __init__(self, module_name: str, source: bytes, kernel_names: tuple[str, ...]):
        self.module_name = module_name
        self.source = source
        self.kernel_names = kernel_names
        self._loaded = False
        self.hip: Optional[ctypes.CDLL] = None
        self._mod: Optional[ctypes.c_void_p] = None
        self.funcs: Dict[str, ctypes.c_void_p] = {}

    def ensure_loaded(self, device_index: int = 0) -> None:
        if self._loaded:
            return
        if not is_rocm_available():
            raise RuntimeError("AMD ROCm GPU is not available.")
        arch = os.environ.get("RDNA3_SPARSE_ATTN_FORCE_ARCH") or get_rocm_arch(device_index)
        if not arch or not is_rdna3_wmma_supported(device_index):
            raise RuntimeError(
                f"GPU architecture '{arch}' does not support RDNA3 Wave32 WMMA kernels "
                f"(supported: {', '.join(SUPPORTED_WMMA_ARCHES)})."
            )

        hip = load_hip_runtime()
        hsaco = compile_hiprtc_hsaco(self.source, self.module_name, arch=arch).read_bytes()
        buf = ctypes.create_string_buffer(hsaco, len(hsaco))
        mod = ctypes.c_void_p()
        if hip.hipModuleLoadData(ctypes.byref(mod), buf) != 0:
            raise RuntimeError(f"hipModuleLoadData failed for {self.module_name}")

        for name in self.kernel_names:
            fn = ctypes.c_void_p()
            if hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")) != 0:
                raise RuntimeError(f"hipModuleGetFunction({name}) failed")
            self.funcs[name] = fn

        self.hip = hip
        self._mod = mod
        self._loaded = True

    def launch(
        self,
        kernel_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args_struct: ctypes.Structure,
        device: torch.device,
        shared_mem_bytes: int = 0,
    ) -> None:
        self.ensure_loaded(device.index or 0)
        assert self.hip is not None
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        ptrs = make_kernel_arg_ptrs(args_struct)
        rc = self.hip.hipModuleLaunchKernel(
            self.funcs[kernel_name],
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            shared_mem_bytes,
            stream,
            ptrs,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel({kernel_name}) failed with rc={rc}")
