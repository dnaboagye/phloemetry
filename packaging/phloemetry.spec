# PyInstaller spec — builds the Phloemetry desktop app on Windows and macOS.
#   pyinstaller packaging/phloemetry.spec
#
# One spec, both OSes. Produces a windowed (no-console) app; on macOS it also
# wraps a .app bundle. See docs/PACKAGING.md for signing/notarization/DMG steps.

import sys
from PyInstaller.utils.hooks import collect_submodules

block_cipher = None

# scikit-image loads some submodules dynamically; collect them so they are bundled.
hiddenimports = (
    collect_submodules("skimage")
    + collect_submodules("scipy")
    + ["PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"]
)

# Trim Qt modules we do not use, to reduce bundle size.
excludes = [
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtMultimedia",
    "tkinter", "torch", "cellpose", "onnxruntime",  # Phase 3 extras are not bundled
]

a = Analysis(
    ["../phloemetry/ui/app.py"],
    pathex=[],
    binaries=[],
    datas=[],                       # add ("../phloemetry/core/models/foo.onnx", "models") in Phase 3
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Phloemetry",
    debug=False,
    strip=False,
    upx=False,
    console=False,                  # windowed app
    disable_windowed_traceback=False,
    target_arch=None,               # build per-arch on macOS (see docs)
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, name="Phloemetry",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Phloemetry.app",
        icon=None,                  # set to packaging/macos/icon.icns when available
        bundle_identifier="org.phloemetry.app",
        info_plist={
            "CFBundleShortVersionString": "0.1.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
