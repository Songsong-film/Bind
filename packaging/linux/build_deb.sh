#!/usr/bin/env bash
# 사용: build_deb.sh <version>   (사전 조건: build/Bind.ofx.bundle 존재)
set -euo pipefail
VERSION="${1:?version required}"
SRC="build/Bind.ofx.bundle"; [ -d "$SRC" ] || { echo "missing $SRC"; exit 1; }
ROOT="$(mktemp -d)/bind_${VERSION}_amd64"
mkdir -p "$ROOT/DEBIAN" "$ROOT/usr/OFX/Plugins" dist
cp -R "$SRC" "$ROOT/usr/OFX/Plugins/"
cat > "$ROOT/DEBIAN/control" <<CTL
Package: bind
Version: ${VERSION}
Section: video
Priority: optional
Architecture: amd64
Maintainer: Bind
Description: Bind - noise reduction OpenFX plugin for DaVinci Resolve
 GPU accelerated (CUDA / OpenCL) temporal and spatial denoiser.
CTL
dpkg-deb --build --root-owner-group "$ROOT" "dist/Bind-${VERSION}-linux-amd64.deb"
