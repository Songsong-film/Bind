#!/usr/bin/env bash
# 사용: build_pkg.sh <version>   (사전 조건: build/Bind.ofx.bundle 존재)
# 서명/공증은 환경변수(시크릿)가 있을 때만 수행: MACOS_APP_IDENTITY, MACOS_INSTALLER_IDENTITY, APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD
set -euo pipefail
VERSION="${1:?version required}"
BUNDLE="build/Bind.ofx.bundle"; [ -d "$BUNDLE" ] || { echo "missing $BUNDLE"; exit 1; }
mkdir -p dist
if [ -n "${MACOS_APP_IDENTITY:-}" ]; then
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE/Contents/MacOS/BindProfiler"
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE/Contents/MacOS/Bind.ofx"
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE"
fi
STAGE="$(mktemp -d)"; mkdir -p "$STAGE/Library/OFX/Plugins"; cp -R "$BUNDLE" "$STAGE/Library/OFX/Plugins/"
PKG="dist/Bind-${VERSION}-macos.pkg"
SIGN=(); [ -n "${MACOS_INSTALLER_IDENTITY:-}" ] && SIGN=(--sign "$MACOS_INSTALLER_IDENTITY" --timestamp)
# bash 3.2(macOS 기본)에서는 set -u 와 빈 배열 전개가 충돌하므로 ${arr[@]+...} 형태를 사용한다
pkgbuild --root "$STAGE" --identifier com.example.bind.pkg --version "$VERSION" --install-location / ${SIGN[@]+"${SIGN[@]}"} "$PKG"
if [ -n "${APPLE_ID:-}" ] && [ -n "${MACOS_INSTALLER_IDENTITY:-}" ]; then
  xcrun notarytool submit "$PKG" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD" --wait
  xcrun stapler staple "$PKG"
fi
