#!/usr/bin/env bash
# 사용: build_pkg.sh <version>   (사전 조건: build/Bind.ofx.bundle 존재)
# 서명/공증은 환경변수(시크릿)가 있을 때만 수행: MACOS_APP_IDENTITY, MACOS_INSTALLER_IDENTITY, APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD
set -euo pipefail
VERSION="${1:?version required}"
BUNDLE="build/Bind.ofx.bundle"; [ -d "$BUNDLE" ] || { echo "missing $BUNDLE"; exit 1; }
mkdir -p dist
# 번들 ID 는 CMake 의 BIND_PLUGIN_ID 한 곳에서 정해지며 Info.plist 에 들어 있다. pkg 식별자도 거기서 파생한다.
PLUGIN_ID="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$BUNDLE/Contents/Info.plist")"
[ -n "$PLUGIN_ID" ] || { echo "CFBundleIdentifier missing in Info.plist"; exit 1; }
if [ -n "${MACOS_APP_IDENTITY:-}" ]; then
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE/Contents/MacOS/BindProfiler"
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE/Contents/MacOS/Bind.ofx"
  codesign --force --options runtime --timestamp --sign "$MACOS_APP_IDENTITY" "$BUNDLE"
  codesign --verify --deep --strict --verbose=2 "$BUNDLE"
  echo "[sign] bundle signed with Developer ID Application"
else
  echo "[skip] MACOS_APP_IDENTITY not set: bundle is NOT code-signed"
fi
STAGE="$(mktemp -d)"; mkdir -p "$STAGE/Library/OFX/Plugins"; cp -R "$BUNDLE" "$STAGE/Library/OFX/Plugins/"
PKG="dist/Bind-${VERSION}-macos.pkg"
SIGN=()
if [ -n "${MACOS_INSTALLER_IDENTITY:-}" ]; then SIGN=(--sign "$MACOS_INSTALLER_IDENTITY" --timestamp); else echo "[skip] MACOS_INSTALLER_IDENTITY not set: .pkg is NOT signed"; fi
# bash 3.2(macOS 기본)에서는 set -u 와 빈 배열 전개가 충돌하므로 ${arr[@]+...} 형태를 사용한다
pkgbuild --root "$STAGE" --identifier "$PLUGIN_ID.pkg" --version "$VERSION" --install-location / ${SIGN[@]+"${SIGN[@]}"} "$PKG"
if [ -n "${MACOS_INSTALLER_IDENTITY:-}" ]; then pkgutil --check-signature "$PKG"; fi
if [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ] && [ -n "${MACOS_INSTALLER_IDENTITY:-}" ]; then
  # notarytool 은 거부(Invalid)되어도 종료 코드 0 일 수 있으므로 결과 문구로 직접 확인한다
  xcrun notarytool submit "$PKG" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD" --wait | tee "${TMPDIR:-/tmp}/notary.log"
  grep -q "status: Accepted" "${TMPDIR:-/tmp}/notary.log" || { echo "notarization was not accepted"; exit 1; }
  xcrun stapler staple "$PKG"
  xcrun stapler validate "$PKG"
else
  echo "[skip] notarization needs APPLE_ID, APPLE_TEAM_ID, APPLE_APP_PASSWORD and a signed .pkg: .pkg is NOT notarized"
fi
