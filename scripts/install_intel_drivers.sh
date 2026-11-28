#!/bin/bash
# ==============================================================================
# Intel GPU Driver Installation Script for XPU/oneAPI Support
# ==============================================================================
#
# Detection-first installer for Intel GPU compute support.
#
# Kernel side: Intel iGPU/dGPU display+compute is IN-TREE and open:
#   - Panther Lake / Lunar Lake / Battlemage use the 'Xe' driver (newer)
#   - older Arc/Iris/Xe use 'i915'
# Never install out-of-band kernel modules.
#
# Userspace: out-of-band intel-compute-runtime (OpenCL) + Level Zero loader.
# PyTorch XPU support is native in torch (the +xpu wheels); IPEX is EOL
# (retired March 2026) and is no longer installed.
#
# Per-distro userspace paths:
#   Arch/Omarchy:  sudo pacman -S intel-compute-runtime level-zero-loader
#                   (level-zero-headers for builds; oneAPI via pacman or Intel's repo)
#   Ubuntu/Debian: Intel apt repo (noble) — body below
#   Fedora/RHEL:   dnf intel-compute-runtime / oneAPI repo
#
# Supports: Intel Arc GPUs, Iris Xe, UHD Graphics, Meteor Lake,
#           Raptor Lake, Alder Lake, Panther Lake integrated graphics
#
# Usage:
#   sudo ./scripts/install_intel_drivers.sh
#   sudo reboot
#
# ==============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=================================${NC}"
echo -e "${BLUE}Intel GPU Driver Installation${NC}"
echo -e "${BLUE}=================================${NC}"
echo ""

# Must be root
if [ "$EUID" -ne 0 ]; then
    echo -e "${RED}ERROR: This script must be run as root (use sudo)${NC}"
    exit 1
fi
ACTUAL_USER=${SUDO_USER:-$USER}

# ==============================================================================
# GATE 1: Hardware detection — exit cleanly (success) with no Intel GPU.
# Safe to run on any machine; only acts when Intel graphics is present.
# ==============================================================================
if ! lspci | grep -iE "vga|3d|display" | grep -qi "intel"; then
    echo -e "${GREEN}No Intel GPU detected on the PCI bus — nothing to do.${NC}"
    echo "This script is safe to run on any machine; it only acts on Intel hardware."
    exit 0
fi
echo -e "${GREEN}✓ Intel GPU detected${NC}"
echo ""

# ==============================================================================
# GATE 2: Kernel driver check (in-tree: Xe or i915 — never out-of-band).
# ==============================================================================
GPU_PCI_LINE=$(lspci | grep -iE "vga|3d|display" | grep -i "intel" | head -n1)
GPU_PCI_ADDR=$(echo "$GPU_PCI_LINE" | awk '{print $1}')
KERNEL_IN_USE=$(lspci -k -s "$GPU_PCI_ADDR" 2>/dev/null | grep "Kernel driver in use" | awk -F': ' '{print $2}')

echo "GPU:           $GPU_PCI_LINE"
echo "Kernel driver: ${KERNEL_IN_USE:-unknown} (in-tree; Xe on Panther Lake+, i915 on older)"
echo ""

if [ "$KERNEL_IN_USE" != "xe" ] && [ "$KERNEL_IN_USE" != "i915" ]; then
    echo -e "${YELLOW}⚠ Kernel driver in use is '$KERNEL_IN_USE', not xe/i915.${NC}"
    echo "  Check that firmware is installed (intel-media-driver / linux-firmware)"
    echo "  and that xe/i915 is not blacklisted. Do NOT install out-of-band modules."
    echo ""
fi

# ==============================================================================
# GATE 3: Userspace — only install when missing. This pipeline's local
# WhisperX ASR runs on CPU for MPS/XPU hosts anyway (CTranslate2 supports
# cuda/cpu), so the compute userspace is optional and we never force it.
# ==============================================================================
if command -v clinfo &>/dev/null && clinfo -l 2>/dev/null | grep -qi "intel"; then
    echo -e "${GREEN}✓ Intel compute userspace already present (clinfo sees Intel OpenCL) — nothing to do.${NC}"
    echo "  For the transcription pipeline, GPU post-processing runs on a llama.cpp"
    echo "  server and WhisperX MPS/XPU hosts fall back to CPU ASR, so no further"
    echo "  compute setup is required."
    exit 0
fi

echo -e "${BLUE}Installing Intel compute userspace (OpenCL + Level Zero)...${NC}"

if command -v pacman &>/dev/null; then
    echo "Arch: pacman -S --needed intel-compute-runtime level-zero-loader"
    # Arch splits Level Zero into -loader (runtime) and -headers (dev). The
    # userspace needs the loader; the headers support compiling against XPU.
    pacman -S --noconfirm --needed intel-compute-runtime level-zero-loader level-zero-headers
elif command -v apt &>/dev/null; then
    # Ubuntu path (noble)
    rm -f /etc/apt/sources.list.d/intel-gpu.list 2>/dev/null || true
    rm -f /etc/apt/keyrings/intel-graphics.gpg 2>/dev/null || true
    apt update
    apt install -y wget gnupg2 software-properties-common
    mkdir -p /etc/apt/keyrings
    wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | gpg --dearmor > /etc/apt/keyrings/intel-graphics.gpg
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble unified" > /etc/apt/sources.list.d/intel-gpu.list
    apt update
    apt install -y intel-opencl-icd intel-level-zero-gpu level-zero
elif command -v dnf &>/dev/null; then
    echo "Fedora: dnf install intel-compute-runtime (loader ships as level-zero or level-zero-loader depending on release)"
    dnf install -y intel-compute-runtime level-zero 2>/dev/null || dnf install -y intel-compute-runtime level-zero-loader
else
    echo -e "${RED}ERROR: No supported package manager (pacman/apt/dnf).${NC}"
    echo "Install intel-compute-runtime + level-zero manually (see script header)."
    exit 1
fi

echo -e "${GREEN}✓ Intel compute userspace installed${NC}"
echo ""
echo "  Reboot if the iGPU was previously unusable; then verify with:"
echo "    clinfo -l | grep -i intel"
echo ""
echo "  NOTE for the transcription pipeline: WhisperX (CTranslate2) supports"
echo "  cuda/cpu only — on Intel hosts the ASR pass runs on CPU while pyannote"
echo "  diarization uses the XPU. Hosted APIs / a llama.cpp server remain the"
echo "  recommended route for heavy post-processing."
echo -e "${GREEN}Done${NC}"
