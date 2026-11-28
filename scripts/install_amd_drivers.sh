#!/bin/bash
# ==============================================================================
# AMD ROCm Driver Installation Script
# ==============================================================================
#
# Detection-first installer for AMD GPU compute support.
#
# Kernel side: the amdgpu driver (including KFD compute) is IN-TREE and open;
# it ships with every modern kernel. Never install out-of-band kernel modules
# for AMD — that path is unsupported and actively harmful.
#
# Userspace: the ROCm/HIP compute stack is out-of-band and version-coupled to
# both the GPU architecture and (for Strix Halo / gfx1151) the kernel:
#   - gfx1151 (Strix Halo: Radeon 8050S/8060S, Ryzen AI MAX) needs ROCm 10.x
#     on kernel >= 6.18.4 (the VGPR-fix kernel). Older ROCm 7.x combos hang.
#   - Official ROCm GPUs (RX 7000+, MI series) use the current ROCm release.
#   - Unofficial RX 6000 (gfx10xx) needs HSA_OVERRIDE_GFX_VERSION and works
#     on the ROCm 6.2.x line.
#
# If a working hand-installed userspace already exists (e.g. /opt/rocm-* or
# ~/opt/rocm-*), the script detects it and does NOT touch it.
#
# Per-distro userspace install paths:
#   Arch/Omarchy:  sudo pacman -S rocm-hip-sdk rocm-opencl-sdk
#   Ubuntu/Debian: AMD apt repo (version selected per GPU arch below)
#   Fedora/RHEL:   dnf rocm-* packages or TheRock builds
#
# Usage:
#   sudo ./install_amd_drivers.sh
#
# Post-install (all distros):
#   sudo usermod -aG render,video $USER   # /dev/kfd access, then re-login
#
# For unofficial RX 6000 series ONLY (gfx10xx — do NOT use on gfx1151):
#   export HSA_OVERRIDE_GFX_VERSION=10.3.0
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
echo -e "${BLUE}AMD ROCm Driver Installation${NC}"
echo -e "${BLUE}=================================${NC}"
echo ""

# Must be root
if [ "$EUID" -ne 0 ]; then
    echo -e "${RED}ERROR: This script must be run as root (use sudo)${NC}"
    exit 1
fi
ACTUAL_USER=${SUDO_USER:-$USER}

# ==============================================================================
# GATE 1: Hardware detection — exit cleanly (success) with no AMD GPU.
# The script is safe to run on any machine; it only acts when AMD is present.
# ==============================================================================
if ! lspci -nn | grep -iE "vga|3d|display" | grep -qiE "\[1002:[0-9a-f]{4}\]|advanced micro devices"; then
    echo -e "${GREEN}No AMD GPU detected on the PCI bus — nothing to do.${NC}"
    echo "This script is safe to run on any machine; it only acts on AMD hardware."
    exit 0
fi
echo -e "${GREEN}✓ AMD GPU detected${NC}"
echo ""

# ==============================================================================
# GATE 2: Identify the GPU architecture and the kernel driver in use.
# ==============================================================================
GPU_PCI_LINE=$(lspci -nn | grep -iE "vga|3d|display" | grep -iE "\[1002:[0-9a-f]{4}\]|advanced micro devices" | head -n1)
GPU_PCI_ADDR=$(echo "$GPU_PCI_LINE" | awk '{print $1}')

KERNEL_IN_USE=$(lspci -k -s "$GPU_PCI_ADDR" 2>/dev/null | grep "Kernel driver in use" | awk -F': ' '{print $2}')
KERNEL_VERSION=$(uname -r)

echo "GPU:            $GPU_PCI_LINE"
echo "Kernel driver:  ${KERNEL_IN_USE:-unknown}"
echo "Kernel version: $KERNEL_VERSION"
echo ""

if [ "$KERNEL_IN_USE" != "amdgpu" ]; then
    echo -e "${YELLOW}⚠ Kernel driver in use is '$KERNEL_IN_USE', not amdgpu.${NC}"
    echo "  The in-tree amdgpu driver ships with the kernel — check that firmware"
    echo "  is installed (linux-firmware-amdgpu / linux-firmware-amd-graphics) and"
    echo "  that amdgpu is not blacklisted. Do NOT install out-of-band kernel modules."
    echo ""
fi

# Strix Halo detection: PCI ID 1002:1586 or Radeon 8050S/8060S / Ryzen AI MAX iGPU
IS_STRIX_HALO=false
if lspci -nn | grep -q "1002:1586" \
   || echo "$GPU_PCI_LINE" | grep -qiE "8050S|8060S|Strix|Radeon Graphics"; then
    IS_STRIX_HALO=true
fi

# ==============================================================================
# GATE 3: Userspace detection — if a working ROCm already exists, report and
# never touch it. Hand-installed stacks (~/opt/rocm-*, /opt/rocm-*) are
# frequently version-matched to a specific application build; replacing them
# via package managers can break running services.
# ==============================================================================
ROCM_PATHS=""
for base in /opt /usr "/home/$ACTUAL_USER/opt" "/home/$ACTUAL_USER/.local"; do
    for d in "$base"/rocm*; do
        [ -d "$d" ] && ROCM_PATHS="$ROCM_PATHS $d"
    done
done

# Also detect a package-manager install
PKG_ROCM=""
if command -v pacman &>/dev/null && pacman -Q rocm-hip-sdk &>/dev/null; then
    PKG_ROCM="rocm-hip-sdk (pacman)"
elif command -v dpkg &>/dev/null && dpkg -s rocm &>/dev/null 2>&1; then
    PKG_ROCM="rocm (apt)"
elif command -v dnf &>/dev/null && dnf list installed rocm-hip-devel &>/dev/null 2>&1; then
    PKG_ROCM="rocm-hip-devel (dnf)"
fi

if [ -n "$ROCM_PATHS" ] || [ -n "$PKG_ROCM" ]; then
    echo -e "${GREEN}✓ Existing ROCm userspace detected — leaving it untouched:${NC}"
    [ -n "$ROCM_PATHS" ] && echo "  Hand-installed:$ROCM_PATHS"
    [ -n "$PKG_ROCM" ] && echo "  Package-managed: $PKG_ROCM"
    echo ""
    echo "If you need a fresh userspace install, remove the existing one first,"
    echo "or install alongside it (e.g. /opt/rocm-<version>) and point your build"
    echo "at it explicitly. This script will not modify a working stack."
    echo ""
else
    # ==============================================================================
    # Userspace install (only when none exists) — per GPU arch and distro.
    # ==============================================================================
    if [ "$IS_STRIX_HALO" = true ]; then
        echo -e "${BLUE}Strix Halo (gfx1151) detected.${NC}"
        echo "  Kernel requirement: >= 6.18.4 (you have $KERNEL_VERSION)."
        echo "  Userspace requirement: ROCm 10.x. Older ROCm 7.x combos hang on gfx1151."
        echo ""
        ROCM_BRANCH="10"
    else
        echo -e "${BLUE}Discrete/other AMD GPU detected.${NC}"
        echo "  Use the current ROCm release; RX 6000 (gfx10xx) additionally needs"
        echo "  HSA_OVERRIDE_GFX_VERSION on the ROCm 6.2.x line."
        echo ""
        ROCM_BRANCH="6.2.4"
    fi

    if command -v pacman &>/dev/null; then
        echo -e "${YELLOW}Arch-based system detected. Installing ROCm userspace via pacman...${NC}"
        echo "  sudo pacman -S --needed rocm-hip-sdk rocm-opencl-sdk"
        pacman -S --noconfirm --needed rocm-hip-sdk rocm-opencl-sdk || {
            echo -e "${RED}ERROR: pacman install failed. Install manually with the command above.${NC}"
            exit 1
        }
    elif command -v apt &>/dev/null; then
        echo -e "${YELLOW}Debian/Ubuntu system detected. Adding AMD ROCm apt repo (branch $ROCM_BRANCH)...${NC}"
        rm -f /etc/apt/sources.list.d/rocm.list 2>/dev/null || true
        apt update
        apt install -y wget gnupg2
        mkdir -p /etc/apt/keyrings
        wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor > /etc/apt/keyrings/rocm.gpg
        UBUNTU_CODENAME=$(lsb_release -cs)
        cat > /etc/apt/sources.list.d/rocm.list << EOF
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/$ROCM_BRANCH $UBUNTU_CODENAME main
EOF
        cat > /etc/apt/preferences.d/rocm-pin-600 << EOF
Package: *
Pin: release o=repo.radeon.com
Pin-Priority: 600
EOF
        apt update
        echo -e "${YELLOW}Installing rocm metapackage (branch $ROCM_BRANCH)...${NC}"
        apt install -y rocm || {
            echo -e "${RED}ERROR: apt install of rocm failed.${NC}"
            echo "For Strix Halo on Ubuntu use the ROCm 10.x repo branch explicitly."
            exit 1
        }
    elif command -v dnf &>/dev/null; then
        echo -e "${YELLOW}Fedora/RHEL system detected.${NC}"
        echo "  sudo dnf install rocm-hip-devel rocm-opencl"
        dnf install -y rocm-hip-devel rocm-opencl || {
            echo -e "${RED}ERROR: dnf install failed. For gfx1151 nightly builds see ROCm/TheRock.${NC}"
            exit 1
        }
    else
        echo -e "${RED}ERROR: No supported package manager (pacman/apt/dnf).${NC}"
        echo "Install ROCm userspace manually per GPU arch (see header of this script)."
        exit 1
    fi
    echo -e "${GREEN}✓ ROCm userspace installed${NC}"
    echo ""
fi

# ==============================================================================
# GATE 4: /dev/kfd access — group membership is the #1 real-world failure.
# amd-smi / rocminfo / HIP apps fail with permission denied unless the user
# is in render (and video). This fix is safe and idempotent.
# ==============================================================================
echo -e "${BLUE}Checking /dev/kfd access for user '$ACTUAL_USER'...${NC}"
if [ -e /dev/kfd ]; then
    NEED_GROUPS=""
    id "$ACTUAL_USER" | grep -qw render || NEED_GROUPS="$NEED_GROUPS render"
    id "$ACTUAL_USER" | grep -qw video || NEED_GROUPS="$NEED_GROUPS video"

    if [ -n "$NEED_GROUPS" ]; then
        for grp in $NEED_GROUPS; do
            echo -e "${YELLOW}Adding $ACTUAL_USER to group '$grp'...${NC}"
            usermod -aG "$grp" "$ACTUAL_USER"
        done
        echo -e "${GREEN}✓ Group membership updated:$NEED_GROUPS${NC}"
        echo -e "${YELLOW}⚠ Log out and back in (or reboot) for group changes to take effect.${NC}"
    else
        echo -e "${GREEN}✓ '$ACTUAL_USER' already has render/video group access${NC}"
    fi
else
    echo -e "${YELLOW}⚠ /dev/kfd not present yet — it appears after the amdgpu compute stack is active.${NC}"
fi
echo ""

# ==============================================================================
# Summary
# ==============================================================================
echo -e "${BLUE}Summary${NC}"
echo "  - Kernel driver: amdgpu (in-tree, open) — never replace with out-of-band modules"
if [ "$IS_STRIX_HALO" = true ]; then
    echo "  - Strix Halo (gfx1151): userspace ROCm 10.x, kernel >= 6.18.4 (you have $KERNEL_VERSION)"
    echo "  - Do NOT set HSA_OVERRIDE_GFX_VERSION on gfx1151 (it is officially supported)"
else
    echo "  - Unofficial RX 6000 (gfx10xx) only: export HSA_OVERRIDE_GFX_VERSION=10.3.0"
fi
echo "  - Verify with: rocminfo | grep gfx   (after re-login)"
echo -e "${GREEN}Done${NC}"
