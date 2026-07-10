#!/usr/bin/env bash
# Build (and optionally sign/notarize) the macOS .app and wrap it in a .dmg.
# Prereqs: pip install pyinstaller ; brew install create-dmg
# Signing/notarization is optional here; see docs/PACKAGING.md for the full flow.
set -euo pipefail

VERSION="0.1.0"
ARCH="$(uname -m)"                       # arm64 or x86_64
APP="dist/Phloemetry.app"
DMG="dist/Phloemetry-${VERSION}-macos-${ARCH}.dmg"

echo "==> Building app with PyInstaller ($ARCH)"
pyinstaller packaging/phloemetry.spec --noconfirm

# --- Optional signing (uncomment and set identity) ---
# IDENTITY="Developer ID Application: NAME (TEAMID)"
# codesign --deep --force --options runtime --sign "$IDENTITY" "$APP"

echo "==> Creating DMG"
rm -f "$DMG"
if command -v create-dmg >/dev/null 2>&1; then
  create-dmg \
    --volname "Phloemetry ${VERSION}" \
    --window-size 520 320 \
    --icon "Phloemetry.app" 130 150 \
    --app-drop-link 390 150 \
    "$DMG" "$APP"
else
  echo "create-dmg not found; falling back to hdiutil"
  hdiutil create -volname "Phloemetry ${VERSION}" -srcfolder "$APP" -ov -format UDZO "$DMG"
fi

# --- Optional notarization (uncomment and fill credentials) ---
# xcrun notarytool submit "$DMG" --apple-id "$APPLE_ID" --team-id "$TEAM_ID" \
#   --password "$APP_SPECIFIC_PW" --wait
# xcrun stapler staple "$DMG"

echo "==> Done: $DMG"
