# Packaging (Phase 4)

Goal: one codebase → a standalone **Windows `.exe`** and a **macOS `.app`/`.dmg`**,
each running fully offline. This document is the plan and the concrete recipes;
the spec/scripts live in `packaging/`.

> Heads-up on the folder name: build tools (Python `venv`, PyInstaller) reject a
> path containing a colon `:`. Keep the project in a colon-free folder such as
> `Sieve Tube and Plate Analysis App`.

## Tooling

- **PyInstaller** for both OSes (one `packaging/phloemetry.spec`).
- **macOS**: `create-dmg` (or `dmgbuild`) to wrap the `.app`; `codesign` +
  `notarytool` for signing/notarization.
- **Windows**: **Inno Setup** (`packaging/windows/installer.iss`) for a friendly
  installer, or ship the one-folder build zipped.

Builds are **not** cross-compilable: build the Windows artifact on Windows and the
macOS artifact on macOS (ideally in CI with a matrix).

## Common concerns

- **Qt plugins**: PyInstaller's PySide6 hook bundles the needed Qt plugins; the
  spec pins `QtCore/QtGui/QtWidgets` and excludes unused Qt modules to cut size.
- **scikit-image / scipy / OpenCV** pull in large native deps. Use
  `opencv-python-headless` (already the runtime dep) to avoid a second Qt copy.
- **Lazy data files**: none required for Phase 1 (no bundled models). Phase 3
  models ship as `.onnx` added via the spec's `datas`.
- **Startup**: `phloemetry.ui.app:main` is the entry point.

## macOS specifics

- **Apple Silicon vs Intel**: build separately on each arch (or build a universal2
  app if all wheels provide universal2; several scientific wheels are arch-
  specific, so a per-arch matrix is the reliable path). The `.dmg` name encodes
  the arch.
- **Gatekeeper**: unsigned apps are blocked by default. Sign with a "Developer ID
  Application" certificate, then notarize:
  ```bash
  codesign --deep --force --options runtime \
    --sign "Developer ID Application: <NAME> (<TEAMID>)" dist/Phloemetry.app
  xcrun notarytool submit Phloemetry.dmg --apple-id <id> --team-id <TEAMID> \
    --password <app-specific-pw> --wait
  xcrun stapler staple Phloemetry.dmg
  ```
- **Hardened runtime** (`--options runtime`) is required for notarization.
- **Permissions**: the app only reads/writes user-chosen files; no special
  entitlements needed beyond the defaults.

## Windows specifics

- Build with PyInstaller (`--windowed` so no console). Ship either:
  - a one-file `.exe` (slower first start, extracts to temp), or
  - a one-folder build wrapped by Inno Setup into `PhloemetrySetup.exe`.
- **Antivirus false positives** are common for PyInstaller one-file exes;
  code-signing the exe with an OV/EV certificate reduces SmartScreen warnings.
- **Long paths / OpenMP**: scikit-image/scipy bundle OpenMP DLLs; the spec keeps
  them. Test on a clean VM without Python installed.

## Reproducible builds

- Pin versions via `requirements-dev.txt` in the build venv.
- CI matrix: `{windows-latest, macos-13 (Intel), macos-14 (Apple Silicon)}`.
- Artifacts: `Phloemetry-<version>-<os>-<arch>.{dmg,exe}`.

## Build commands (once tooling is installed)

```bash
# both OSes
pip install -e ".[gui]" pyinstaller
pyinstaller packaging/phloemetry.spec

# macOS dmg
bash packaging/macos/build_dmg.sh

# Windows installer (on Windows, with Inno Setup installed)
iscc packaging\windows\installer.iss
```
