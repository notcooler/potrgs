#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 22.04 GPU box (tested on an NVIDIA RTX 3060 container,
# driver 580, NVIDIA_DRIVER_CAPABILITIES=all). Run as root. Then: scripts/fetch_data.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# libvulkan1 = the Vulkan loader (the NVIDIA ICD alone is not enough for wgpu);
# poppler-utils = pdftotext for docs/reference/potr.txt.
apt-get install -y -qq libvulkan1 vulkan-tools poppler-utils build-essential pkg-config curl unzip
command -v cargo >/dev/null || [ -x "$HOME/.cargo/bin/cargo" ] || \
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
# The discrete GPU must be listed, not only llvmpipe:
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType" || true
echo "now: source ~/.cargo/env && cargo build --release && ./target/release/potr info"
