#!/usr/bin/env python3
"""
Common utilities shared across transcription pipeline scripts.
Provides colors, formatters, validation, and file operations.
"""

import os
import sys
from pathlib import Path


# ============================================================================
# ANSI Color Codes and Formatters
# ============================================================================

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def success(msg):
    """Format success message with green checkmark."""
    return f"{Colors.GREEN}✓{Colors.RESET} {msg}"


def failure(msg):
    """Format failure message with red X."""
    return f"{Colors.RED}✗{Colors.RESET} {msg}"


def skip(msg):
    """Format skip message with yellow symbol."""
    return f"{Colors.YELLOW}⊘{Colors.RESET} {msg}"


# ============================================================================
# API Key Validation
# ============================================================================

def validate_api_key(env_var):
    """
    Validate API key. Returns (key, error_msg).
    
    Args:
        env_var: Environment variable name to check
    
    Returns:
        Tuple of (key, error_message). If key exists, error_message is None.
        If key missing, key is None and error_message describes the issue.
    """
    key = os.environ.get(env_var, '').strip()
    if not key:
        return None, f"{env_var} not set"
    return key, None


# ============================================================================
# GPU and Process Management
# ============================================================================

def cleanup_gpu_memory(force_cpu=False):
    """
    GPU memory cleanup to prevent CUDA OOM errors.
    Clears PyTorch cache and forces garbage collection.
    
    Args:
        force_cpu: If True, skip GPU-specific cleanup
    """
    import gc
    
    # Clear PyTorch GPU cache and force garbage collection
    if not force_cpu:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except:
            pass
    
    # Python garbage collection
    gc.collect()


# ============================================================================
# Local-Mode Resource Gate
# ============================================================================

# Baseline hardware assumed for on-box ASR + diarization:
#   - 32 GB installed RAM (CPU runs load large-v3 + pyannote in one process)
#   - 8 GB VRAM headroom for the GPU path (large-v3 weights are ~3 GB in
#     fp16/q8; pyannote 3.1 peaks ~3 GB; they run sequentially, so 4 GB is the
#     absolute floor and 8 GB leaves real headroom)
MIN_LOCAL_RAM_GB = 32
MIN_LOCAL_VRAM_GB = 8
MIN_USABLE_VRAM_GB = 4


class LocalResourcesError(RuntimeError):
    """Raised when the box is below the local-mode hardware baseline."""


def _standard_capacity(gib):
    """Round a raw total up to the nearest common module capacity.

    MemTotal excludes firmware/kernel reservations, so a 32 GB machine reports
    ~30 GiB. Rounding recovers the number printed on the box, which is what the
    gate means by "32 GB physical".
    """
    standards = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
                 768, 1024, 1536, 2048)
    for cap in standards:
        if gib <= cap:
            return cap
    return int(gib)


def installed_ram_gb():
    """Installed physical RAM in GB, rounded to a standard capacity (0 = unknown)."""
    total_bytes = 0
    try:
        total_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_bytes = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError):
            return 0
    if total_bytes <= 0:
        return 0
    return _standard_capacity(total_bytes / (1024 ** 3))


def available_ram_gb():
    """Currently available RAM in GB (MemAvailable), or 0 if unknown."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024 ** 2), 1)
    except (OSError, ValueError):
        pass
    return 0.0


def accelerator_memory():
    """Return (device, vram_gb) for the best PyTorch accelerator, or (None, 0).

    Best-effort: torch is not required (cloud-only installs), and not every
    backend exposes total device memory.
    """
    try:
        import torch
    except Exception:
        return None, 0.0

    def _gb(num_bytes):
        return round(num_bytes / (1024 ** 3), 1)

    try:
        if torch.cuda.is_available():
            return "cuda", _gb(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        pass
    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            return "xpu", _gb(xpu.get_device_properties(0).total_memory)
    except Exception:
        pass
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            rec = getattr(torch.mps, "recommended_max_memory", None)
            return "mps", (_gb(rec()) if rec else 0.0)
    except Exception:
        pass
    return None, 0.0


def check_local_resources(force_cpu=False, allow_low_mem=False):
    """Enforce the local-mode hardware baseline; raise LocalResourcesError if short.

    Local transcription is CPU/RAM-bound even on a GPU box (whisper large-v3 +
    pyannote run in the same process). Rather than quietly degrading to a tiny
    model on a laptop, refuse with an explicit message; --allow-low-mem or
    TRANSCRIPTS_MIN_LOCAL_RAM_GB downgrades that to a warning.

    Returns True is never returned on failure; callers just invoke it.
    """
    min_ram = MIN_LOCAL_RAM_GB
    override = os.environ.get("TRANSCRIPTS_MIN_LOCAL_RAM_GB", "").strip()
    if override:
        try:
            min_ram = float(override)
        except ValueError:
            pass

    ram = installed_ram_gb()
    if ram and ram < min_ram:
        msg = (
            f"Local mode needs {min_ram:.0f} GB physical RAM; this box has {ram} GB.\n"
            f"    Use --allow-low-mem to proceed anyway (expect slow runs / OOM), or\n"
            f"    use a cloud transcriber (assemblyai) instead."
        )
        if not allow_low_mem:
            raise LocalResourcesError(msg)
        print(failure(f"  ⚠ Below RAM baseline (override):\n    {msg}"))
    elif ram:
        print(f"  ✓ RAM: {ram} GB installed (available {available_ram_gb()} GB)")

    avail = available_ram_gb()
    if ram and avail and avail < 8:
        print(failure(
            f"  ⚠ Only {avail} GB RAM available of {ram} GB installed — "
            "close apps before a local run or expect OOM"
        ))

    if force_cpu:
        print("  ✓ Accelerator: CPU (forced)")
        return

    device, vram = accelerator_memory()
    if not device:
        print("  ✓ Accelerator: CPU (no PyTorch accelerator detected)")
        return

    if not vram:
        print(f"  ✓ Accelerator: {device} (VRAM size unavailable)")
        return

    print(f"  ✓ Accelerator: {device} with {vram} GB VRAM")
    if vram < MIN_USABLE_VRAM_GB:
        print(failure(
            f"  ⚠ {vram} GB VRAM is below the {MIN_USABLE_VRAM_GB} GB usable floor — "
            "prefer --force-cpu, or use a small model"
        ))
    elif vram < MIN_LOCAL_VRAM_GB:
        print(failure(
            f"  ⚠ {vram} GB VRAM is below the {MIN_LOCAL_VRAM_GB} GB baseline for "
            "large-v3; large-v3 will be tight. Use a smaller model "
            "(WHISPER_CPP_MODEL_NAME=small.en) or --force-cpu"
        ))


def ensure_nvidia_lib_path():
    """Auto-detect pip-installed NVIDIA library dirs and make them available.

    When CUDA libraries (cublas, nvrtc, cudnn, etc.) are installed via pip
    (e.g. nvidia-cublas-cu12), they live under the venv's site-packages/nvidia/
    but aren't on the system library path. This function discovers all such
    lib dirs, sets LD_LIBRARY_PATH for child processes, and preloads critical
    shared libraries via ctypes so dlopen can find them in the current process.

    Safe to call multiple times; already-loaded libraries are skipped.
    """
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    nvidia_base = os.path.join(sys.prefix, "lib", py_ver, "site-packages", "nvidia")

    nvidia_lib_dirs = []

    # 1. Check pip-installed nvidia packages (e.g. nvidia-cublas-cu12)
    if os.path.isdir(nvidia_base):
        nvidia_lib_dirs = [
            os.path.join(nvidia_base, entry, "lib")
            for entry in os.listdir(nvidia_base)
            if os.path.isdir(os.path.join(nvidia_base, entry, "lib"))
        ]

    # 2. Fallback: check for bundled CUDA 12 libraries (e.g. an
    #    ollama install at /usr/local/lib/ollama/cuda_v12)
    if not nvidia_lib_dirs:
        ollama_cuda = "/usr/local/lib/ollama/cuda_v12"
        if os.path.isdir(ollama_cuda):
            nvidia_lib_dirs = [ollama_cuda]

    if not nvidia_lib_dirs:
        return

    # Set LD_LIBRARY_PATH for any child processes (e.g. ffmpeg)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    missing = [d for d in nvidia_lib_dirs if d not in existing]
    if missing:
        os.environ["LD_LIBRARY_PATH"] = ":".join(missing) + (":" + existing if existing else "")

    # Preload critical NVIDIA shared libraries via ctypes so dlopen finds them
    # in the current process (os.environ changes don't always affect dlopen)
    import ctypes
    import glob
    for lib_dir in nvidia_lib_dirs:
        for so_file in glob.glob(os.path.join(lib_dir, "lib*.so*")):
            # Skip .so symlinks that point to versioned files (avoid double-loading)
            if os.path.islink(so_file):
                continue
            try:
                ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass  # Some libs may have unresolved deps; that's fine
