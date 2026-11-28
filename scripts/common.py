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

    # 2. Fallback: check Ollama's bundled CUDA libraries
    #    When no system CUDA toolkit or pip nvidia packages are installed,
    #    Ollama bundles CUDA 12 libs at /usr/local/lib/ollama/cuda_v12/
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
