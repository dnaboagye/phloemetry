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
- **Bundled model**: the spec's `datas` ships `phloemetry/models/` and
  `phloemetry/resources/` (the logo), preserving the `phloemetry/` prefix so
  `phloemetry.paths` finds them under `sys._MEIPASS` in the frozen app. As of
  0.2.0 that folder holds **only `Desmond_unet_v1`**, so it is the single built-in
  model — no separate download. Experimental models live in `models_experimental/`
  (outside the packaged tree) and are loaded with **Browse for .onnx file…** when
  wanted. ONNX Runtime is bundled too (torch is excluded — it is training-only).
- **Version**: the spec reads `phloemetry/version.py` and stamps
  `CFBundleShortVersionString`, so bundle metadata cannot drift from the package.
- **App icon**: `packaging/icons/Phloemetry.icns` (macOS `BUNDLE`) and
  `Phloemetry.ico` (Windows `EXE`), generated from `phloemetry/resources/logo.png`.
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

## Update check

`phloemetry/core/updates.py` asks
`https://api.github.com/repos/<REPO>/releases/latest` for the newest published
release, compares its tag (`vX.Y.Z`) with `phloemetry/version.py`, and picks the
release file for the computer it runs on by name: `Phloemetry-arm64.dmg` or
`Phloemetry-x86_64.dmg` on macOS, `Phloemetry-windows-x64.zip` on Windows. These
are the names `.github/workflows/build.yml` uploads on a tag push, so a release
made by the workflow needs nothing extra. Drafts and pre-releases are not
returned by that endpoint and are never offered.

The GUI runs the check on a daemon thread from Help > "Check for updates…", and
once a day at start-up (`MainWindow.schedule_update_check`, called from
`ui/app.py`). Preferences `update_check_enabled`, `update_last_checked` and
`update_skipped_version` live in `~/.phloemetry/prefs.json`.

The app does not replace itself. Download hands the file's address to the web
browser, the user opens the disk image or zip, and the operating system checks
the download as it would any other. Replacing a signed, notarised `.app` from
inside the running app is where self-updaters break (permissions on
`/Applications`, quarantine, a half-copied bundle), and it would need its own
signature check on the download; a framework such as Sparkle is the way to do
that if it is ever wanted.

Requirements:

- **The releases must be public.** The request is anonymous. For a private
  repository GitHub answers 404, the same as for a repository with no release,
  and the app reports that no public release exists. Either make the
  repository public, or keep the source private and publish the installers in
  a separate public repository that holds only releases, then set `REPO` in
  `core/updates.py` to it and have the workflow upload there
  (`gh release upload --repo <owner>/<releases-repo>`, with a token that can
  write to it stored as an Actions secret). Never ship a token in the app.
- **`version.py` must match the tag.** A build whose version is not lower than
  the latest release is treated as up to date.
- **`certifi` must be in the bundle.** A frozen Python on macOS has no system
  certificate file. The spec lists `certifi` as a hidden import and PyInstaller
  collects its `cacert.pem`. Certificate checking is never switched off.
- Only addresses under `https://github.com/<REPO>/` taken from the reply are
  opened; anything else in a reply is ignored.

Only one request leaves the computer per check. GitHub sees the IP address and
the user agent `Phloemetry/<version>`.

## Reproducible builds

- Pin versions via `requirements-dev.txt` in the build venv.
- CI matrix: `{windows-latest, macos-13 (Intel), macos-14 (Apple Silicon)}`.
- Artifacts: `Phloemetry-<version>-<os>-<arch>.{dmg,exe}`.

## Entry point

The spec builds **`packaging/launcher.py`**, not `phloemetry/ui/app.py` directly.
The GUI module uses package-relative imports, which fail if it is frozen as the
top-level `__main__` script (`attempted relative import with no known parent
package`). The launcher imports `phloemetry.ui.app:main` properly.

## Build commands

```bash
pip install -e ".[gui,ml]" pyinstaller
pyinstaller packaging/phloemetry.spec --noconfirm

# macOS: wrap the .app in a drag-to-Applications DMG
mkdir -p /tmp/dmgstage && cp -R dist/Phloemetry.app /tmp/dmgstage/ \
  && ln -s /Applications /tmp/dmgstage/Applications
hdiutil create -volname "Phloemetry 0.1.0" -srcfolder /tmp/dmgstage -ov \
  -format UDZO dist/Phloemetry-0.1.0-macos-arm64.dmg
#   (or: bash packaging/macos/build_dmg.sh, which uses create-dmg when available)

# Windows (must run ON Windows — PyInstaller does not cross-compile):
pyinstaller packaging\phloemetry.spec --noconfirm
iscc packaging\windows\installer.iss      # optional Inno Setup installer
```

## Verified build (macOS, Apple Silicon)

| Artifact | Result |
|---|---|
| `dist/Phloemetry.app` | 417 MB, launches cleanly |
| `dist/Phloemetry-0.1.0-macos-arm64.dmg` | 185 MB, mounts with an Applications alias |
| Built-in model | `Contents/Resources/phloemetry/models/Desmond_unet_v1/model.onnx` (reachable via the `Contents/Frameworks/phloemetry` → Resources symlink that `_MEIPASS` resolves) |
| ONNX Runtime | `libonnxruntime.*.dylib` bundled — model detection works offline |
| Icon / id | `Phloemetry.icns`, `org.phloemetry.app` |

**Unsigned build:** Gatekeeper blocks it on first open. Right-click the app →
**Open** → **Open** (once per machine), or sign/notarize per the steps above.
