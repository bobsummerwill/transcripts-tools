#!/bin/bash
# ==============================================================================
# NVIDIA Driver & CUDA Runtime Installation
# ==============================================================================
#
# Detection-first installer for NVIDIA GPU compute support.
#
# OPEN vs PROPRIETARY kernel modules (the R560+ split):
#   - Since the R560 series, NVIDIA's OPEN kernel modules (MIT/GPL,
#     github.com/NVIDIA/open-gpu-kernel-modules) are the DEFAULT and
#     recommended flavor for Turing (GTX 16/RTX 20) and newer GPUs.
#     NVIDIA is transitioning fully to the open modules.
#   - The PROPRIETARY (closed) modules remain REQUIRED for Maxwell, Pascal
#     and Volta GPUs, which the open modules do not support.
#   - The two flavors are mutually exclusive in a running kernel.
#
# Kernel modules are OUT-OF-BAND (DKMS) on every distro — unlike AMD's
# in-tree amdgpu. The userspace (nvidia-utils) matches either flavor.
#
# CUDA runtime libs: CTranslate2/faster-whisper (used by WhisperX) links
# against CUDA 12 (libcublas.so.12 etc.), even though the PyTorch venv may
# install cu130 wheels that bundle their own CUDA. The CUDA 12 runtime libs
# below are load-bearing for local transcription and are kept pinned.
#
# Per-distro commands:
#   Arch/Omarchy (Turing+):  sudo pacman -S nvidia-open nvidia-utils
#   Arch/Omarchy (Maxwell-  sudo pacman -S nvidia nvidia-utils
#                    Pascal/Volta — proprietary flavor required)
#   Fedora:                  sudo dnf install akmod-nvidia xorg-x11-drv-nvidia-cuda
#   Ubuntu/Debian:           sudo ubuntu-drivers install   (picks open by default on Turing+)
#
# Usage:
#   sudo ./scripts/install_nvidia_drivers.sh
#   sudo reboot
#
# ==============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=================================${NC}"
echo -e "${BLUE}NVIDIA Driver Installation${NC}"
echo -e "${BLUE}=================================${NC}"
echo ""

# Must be root
if [ "$EUID" -ne 0 ]; then
    echo -e "${RED}ERROR: This script must be run as root (use sudo)${NC}"
    exit 1
fi

# ==============================================================================
# GATE 1: Hardware detection — exit cleanly (success) with no NVIDIA GPU.
# Safe to run on any machine; only acts when NVIDIA hardware is present.
# ==============================================================================
if ! lspci | grep -iE "vga|3d|display" | grep -qi nvidia; then
    echo -e "${GREEN}No NVIDIA GPU detected on the PCI bus — nothing to do.${NC}"
    echo "This script is safe to run on any machine; it only acts on NVIDIA hardware."
    exit 0
fi
echo -e "${GREEN}✓ NVIDIA GPU detected${NC}"
echo ""

CURRENT_KERNEL=$(uname -r)
TOTAL_STEPS=5
step=1

# ==============================================================================
# Step 1: Distro dispatch — install the kernel module flavor that matches the
# GPU architecture (open for Turing+, proprietary for Maxwell/Pascal/Volta).
# ==============================================================================
echo -e "${YELLOW}[${step}/${TOTAL_STEPS}] Installing NVIDIA kernel modules + userspace...${NC}"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)
# Rough arch sniff from the GPU name when the driver isn't up yet:
# GTX 9xx/10xx = Maxwell/Pascal -> proprietary; GTX 16xx/RTX = Turing+ -> open.
NEEDS_PROPRIETARY=false
if echo "$GPU_NAME" | grep -qE "GTX (9|10)[0-9]{2}"; then
    NEEDS_PROPRIETARY=true
fi

if command -v pacman &>/dev/null; then
    if [ "$NEEDS_PROPRIETARY" = true ]; then
        echo "Arch: installing PROPRIETARY kernel modules (pre-Turing GPU detected)."
        echo "      Prebuilt 'nvidia' only matches the stock 'linux' kernel; on a custom"
        echo "      kernel use 'nvidia-dkms' instead."
        pacman -S --noconfirm --needed nvidia nvidia-utils
    else
        echo "Arch: installing OPEN kernel modules (default for Turing+ per NVIDIA R560+)."
        echo "      Pre-Turing (Maxwell/Pascal/Volta) GPUs must use 'nvidia' (proprietary) instead."
        # Kernel-aware package choice:
        #  - Omarchy ships prebuilt open modules matched to its kernel flavors
        #    (linux-omarchy / -eevdf / -muqss). Plain 'nvidia-open' only matches
        #    the stock Arch 'linux' kernel.
        #  - Other custom kernels need the DKMS variant.
        KERNEL_PKG=""
        for k in linux-omarchy linux-omarchy-eevdf linux-omarchy-muqss; do
            if pacman -Q "$k" &>/dev/null; then KERNEL_PKG="$k"; break; fi
        done

        if [ -n "$KERNEL_PKG" ]; then
            MODULE_PKG="${KERNEL_PKG}-nvidia-open"
            echo "Omarchy kernel detected ($KERNEL_PKG): installing matched prebuilt open modules."
            pacman -S --noconfirm --needed "$MODULE_PKG" nvidia-utils
        elif [[ "$CURRENT_KERNEL" != *arch* ]] && ! pacman -Q linux &>/dev/null; then
            echo "Custom kernel detected ($CURRENT_KERNEL): installing DKMS open modules."
            pacman -S --noconfirm --needed nvidia-open-dkms nvidia-utils
        else
            pacman -S --noconfirm --needed nvidia-open nvidia-utils
        fi
    fi
elif command -v dnf &>/dev/null; then
    echo "Fedora: installing akmod-nvidia (builds the open flavor on Turing+ by default)."
    dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda
elif command -v ubuntu-drivers &>/dev/null; then
    echo "Ubuntu: ubuntu-drivers install (selects the open kernel module on Turing+)."
    ubuntu-drivers install
else
    echo -e "${RED}ERROR: ubuntu-drivers not available on this distro; install the NVIDIA driver with your package manager (e.g. pacman -S nvidia-open nvidia-utils / dnf install akmod-nvidia).${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Kernel modules + userspace installed${NC}"
echo ""
step=$((step + 1))

# ==============================================================================
# Step 2: Verify current kernel has a matching NVIDIA module
# ==============================================================================
echo -e "${YELLOW}[${step}/${TOTAL_STEPS}] Verifying NVIDIA module for current kernel...${NC}"
echo "Current kernel: $CURRENT_KERNEL"

if modinfo -k "$CURRENT_KERNEL" nvidia &> /dev/null; then
    echo -e "${GREEN}✓ NVIDIA kernel module is available for $CURRENT_KERNEL${NC}"
else
    echo -e "${RED}ERROR: No NVIDIA kernel module found for $CURRENT_KERNEL${NC}"
    echo ""
    echo "The driver packages were installed, but they do not match the currently"
    echo "running kernel. This usually means either:"
    echo "  - a newer kernel was installed and you need to reboot into it, or"
    echo "  - the NVIDIA module for $CURRENT_KERNEL was not installed/built (DKMS failure)."
    echo ""
    echo "Check these commands after rebooting or fixing the kernel packages:"
    echo "  uname -r"
    echo "  modinfo -k \$(uname -r) nvidia"
    echo ""
    exit 1
fi
echo ""
step=$((step + 1))

# ==============================================================================
# Step 3: CUDA runtime libraries.
# ==============================================================================
echo -e "${YELLOW}[${step}/${TOTAL_STEPS}] Installing CUDA runtime libraries...${NC}"

if command -v pacman &>/dev/null; then
    # CTranslate2/faster-whisper links CUDA 12 (libcublas.so.12 etc.).
    # Arch official repos only carry the current major ('cuda', now 13.x), so
    # the CUDA 12 libs come from the venv's pip packages (nvidia-cublas-cu12
    # and friends, pulled in by the cu12x/cu130 torch wheels). The pipeline's
    # ensure_nvidia_lib_path() discovers and preloads those pip lib dirs, so
    # no system CUDA 12 install is needed on Arch.
    echo "Arch: CUDA 12 runtime comes via the venv's pip nvidia-*-cu12 packages"
    echo "      (preloaded by scripts/common.py:ensure_nvidia_lib_path)."
    echo "      Optionally install the current toolkit for other tooling:"
    echo "      sudo pacman -S cuda  # (CUDA 13.x; not required by this pipeline)"
    if ! pacman -Q nvidia-utils &>/dev/null; then
        echo -e "${YELLOW}⚠ nvidia-utils not installed yet — run the kernel-module step first.${NC}"
    fi
elif command -v dnf &>/dev/null; then
    echo "Fedora: installing CUDA runtime via dnf."
    dnf install -y xorg-x11-drv-nvidia-cuda
elif command -v apt &>/dev/null; then
    echo "Ubuntu: CUDA 12 runtime libraries pinned so the repo cannot override driver packages."
    apt install -y wget

    if ! dpkg -l cuda-keyring 2>/dev/null | grep -q "^ii"; then
        echo "Adding NVIDIA CUDA repository keyring..."
        wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
        dpkg -i /tmp/cuda-keyring.deb
        rm -f /tmp/cuda-keyring.deb
    fi

    cat > /etc/apt/preferences.d/cuda-runtime-no-driver-overrides <<'EOF'
Package: nvidia-* libnvidia-* linux-modules-nvidia-* xserver-xorg-video-nvidia-* cuda-drivers* nvidia-firmware-* nvidia-kernel-*
Pin: origin developer.download.nvidia.com
Pin-Priority: -1
EOF

    apt update

    # Minimal CUDA runtime libraries needed by CTranslate2/faster-whisper.
    # These link libcublas.so.12 (CUDA 12); PyTorch cu130 wheels bundle their own.
    apt install -y libcublas-12-8 libcurand-12-8 libcusparse-12-8 libcusolver-12-8
else
    echo -e "${YELLOW}⚠ No known package manager for CUDA runtime libs; relying on venv-bundled pip CUDA.${NC}"
fi
echo -e "${GREEN}✓ CUDA runtime libraries step complete${NC}"
echo ""
step=$((step + 1))

# ==============================================================================
# Step 4: nvidia-smi status (may not work until reboot)
# ==============================================================================
echo -e "${YELLOW}[${step}/${TOTAL_STEPS}] Checking nvidia-smi status (may not work until reboot)...${NC}"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi | head -n 15 || echo -e "${YELLOW}⚠ nvidia-smi present but not yet functional (reboot likely required).${NC}"
else
    echo -e "${YELLOW}⚠ nvidia-smi not yet available; a reboot is likely required.${NC}"
fi
echo ""
step=$((step + 1))

# ==============================================================================
# Step 5: Guidance
# ==============================================================================
echo -e "${YELLOW}[${step}/${TOTAL_STEPS}] Final notes${NC}"
echo "  1. Reboot to load the new kernel modules:"
echo "     sudo reboot"
echo "  2. After reboot, verify:"
echo "     nvidia-smi"
echo "  3. Kernel module flavor check (open = 'Dual MIT/GPL'; required on Turing+):"
echo "     cat /proc/driver/nvidia/version"
echo "  4. Open modules support Turing+ GPUs. Pre-Turing (Maxwell/Pascal/Volta) requires"
echo "     the proprietary flavor ('nvidia' / 'nvidia-dkms' instead of 'nvidia-open')."
echo ""
echo -e "${GREEN}NVIDIA driver installation complete.${NC}"
