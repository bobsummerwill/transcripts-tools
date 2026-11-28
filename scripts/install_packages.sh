#!/bin/bash
# ==============================================================================
# System Package Installation Script
# ==============================================================================
#
# DESCRIPTION:
#   Installs system-level dependencies required by the WhisperX transcription
#   pipeline. These packages are the same regardless of GPU vendor.
#
# SUPPORTED OPERATING SYSTEMS:
#   - macOS 14+ (via Homebrew)
#   - Arch Linux / Arch-based (Omarchy, EndeavourOS, Manjaro...) (via pacman)
#   - Ubuntu / Debian / Mint and derivatives (via apt)
#   - Fedora / RHEL / CentOS (via dnf)
#
# For anything else, install the equivalents manually:
#   ffmpeg, a C/C++ toolchain, curl, git, OpenSSL headers, Python 3 + venv.
#
# USAGE:
#   sudo ./scripts/install_packages.sh
#
# See also: install_venv.sh (Python venv setup, no sudo required)
# ==============================================================================

set -e

# Terminal color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}System Package Installation${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# ==============================================================================
# OS / Package-Manager Detection
# ==============================================================================
echo -e "${YELLOW}[1/2] Detecting operating system...${NC}"

OS_TYPE=""
PKG_MGR=""

if [[ "$OSTYPE" == "darwin"* ]]; then
    OS_TYPE="macos"
    OS_VERSION=$(sw_vers -productVersion)
    OS_MAJOR=$(echo "$OS_VERSION" | cut -d. -f1)
    echo "Detected macOS version: $OS_VERSION"

    if [ "$OS_MAJOR" -lt 14 ]; then
        echo -e "${RED}ERROR: Unsupported macOS version${NC}"
        echo "This script requires macOS 14 (Sonoma) or newer."
        echo "Your version: $OS_VERSION"
        exit 1
    fi
    echo -e "${GREEN}✓ macOS ${OS_MAJOR}.x detected${NC}"

    if ! command -v brew &> /dev/null; then
        echo -e "${RED}ERROR: Homebrew not installed${NC}"
        echo "Homebrew is required for macOS installations."
        echo "Install it from: https://brew.sh"
        exit 1
    fi
    echo -e "${GREEN}✓ Homebrew is installed${NC}"
    PKG_MGR="brew"

elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    if [ ! -f /etc/os-release ]; then
        echo -e "${RED}ERROR: Cannot detect Linux distribution${NC}"
        exit 1
    fi
    source /etc/os-release
    DISTRO_NAME="${PRETTY_NAME:-$ID $VERSION_ID}"
    echo "Detected distribution: $DISTRO_NAME"

    if command -v pacman &>/dev/null; then
        OS_TYPE="arch"
        PKG_MGR="pacman"
        echo -e "${GREEN}✓ Arch-based distribution detected (pacman)${NC}"
    elif command -v apt &>/dev/null; then
        OS_TYPE="debian"
        PKG_MGR="apt"
        echo -e "${GREEN}✓ Debian/Ubuntu-based distribution detected (apt)${NC}"
    elif command -v dnf &>/dev/null; then
        OS_TYPE="fedora"
        PKG_MGR="dnf"
        echo -e "${GREEN}✓ Fedora/RHEL-based distribution detected (dnf)${NC}"
    else
        echo -e "${RED}ERROR: No supported package manager found${NC}"
        echo "Supported: pacman, apt, dnf. Install manually instead:"
        echo "  ffmpeg, C/C++ toolchain, curl, git, OpenSSL headers, Python 3 + venv"
        exit 1
    fi

    # Root/sudo check for system package install
    if [ "$EUID" -ne 0 ]; then
        echo -e "${RED}ERROR: This script must be run as root (use sudo)${NC}"
        exit 1
    fi
else
    echo -e "${RED}ERROR: Unsupported operating system${NC}"
    echo "Supported: macOS 14+, Arch-based, Debian/Ubuntu-based, Fedora/RHEL-based."
    echo "For anything else install manually: ffmpeg, C/C++ toolchain, curl, git,"
    echo "OpenSSL headers, Python 3 + venv."
    exit 1
fi

echo ""

# ==============================================================================
# Install System Dependencies
# ==============================================================================
echo -e "${YELLOW}[2/2] Installing system dependencies...${NC}"

case "$PKG_MGR" in
    brew)
        echo "Installing required packages via Homebrew:"
        echo "  - ffmpeg: Audio/video processing for WhisperX"
        echo "  - python@3.12: Python 3.12 interpreter"
        echo "  - git: Version control for installing packages from GitHub"

        brew list ffmpeg &>/dev/null || brew install ffmpeg
        brew list python@3.12 &>/dev/null || brew install python@3.12
        brew list git &>/dev/null || brew install git
        ;;

    pacman)
        echo "Installing required system packages:"
        echo "  - base-devel: C/C++ compilers and build tooling"
        echo "  - ca-certificates: SSL/TLS certificates"
        echo "  - curl: HTTP client for API requests"
        echo "  - ffmpeg: Audio/video processing for WhisperX"
        echo "  - git: Version control"
        echo "  - openssl: SSL development libraries"
        echo "  - python: Python 3 interpreter"
        echo "  - python-pip / python-virtualenv: Python packaging and venvs"

        # Refresh indexes only if requested DB is missing (idempotent-friendly)
        pacman -Sy --noconfirm --needed \
          base-devel \
          ca-certificates \
          curl \
          ffmpeg \
          git \
          openssl \
          python \
          python-pip \
          python-virtualenv
        ;;

    apt)
        echo "Installing required system packages:"
        echo "  - build-essential: C/C++ compilers for building Python packages"
        echo "  - ca-certificates: SSL/TLS certificates for secure connections"
        echo "  - curl: HTTP client for API requests"
        echo "  - ffmpeg: Audio/video processing for WhisperX"
        echo "  - git: Version control for installing packages from GitHub"
        echo "  - libcurl4-openssl-dev: cURL development libraries"
        echo "  - libssl-dev: SSL development libraries"
        echo "  - python3-dev: Python headers for compiling extensions"
        echo "  - python3-pip: Python package installer"
        echo "  - python3-venv: Python virtual environment support"

        apt update
        apt install -y \
          build-essential \
          ca-certificates \
          curl \
          ffmpeg \
          git \
          libcurl4-openssl-dev \
          libssl-dev \
          python3-dev \
          python3-pip \
          python3-venv
        ;;

    dnf)
        echo "Installing required system packages:"
        echo "  - gcc / make: C/C++ compilers and build tooling"
        echo "  - ca-certificates: SSL/TLS certificates"
        echo "  - curl: HTTP client for API requests"
        echo "  - ffmpeg: Audio/video processing for WhisperX"
        echo "  - git: Version control"
        echo "  - openssl-devel: SSL development libraries"
        echo "  - python3-devel: Python headers for compiling extensions"
        echo "  - python3-pip: Python package installer"

        dnf install -y \
          gcc make \
          ca-certificates \
          curl \
          ffmpeg \
          git \
          openssl-devel \
          python3-devel \
          python3-pip
        ;;
esac

echo -e "${GREEN}✓ System dependencies installed${NC}"
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}✓ System packages installed successfully${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Next step: Run install_venv.sh to create Python virtual environments"
echo "  ./scripts/install_venv.sh --nvidia   # NVIDIA GPU"
echo "  ./scripts/install_venv.sh --amd      # AMD GPU"
echo "  ./scripts/install_venv.sh --intel    # Intel GPU"
echo "  ./scripts/install_venv.sh --cpu      # CPU-only"
echo "  ./scripts/install_venv.sh --all      # All backends"
