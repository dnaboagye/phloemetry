# PyInstaller spec — builds the Phloemetry desktop app on Windows and macOS.
#   pyinstaller packaging/phloemetry.spec
#
# One spec, both OSes. Produces a windowed (no-console) app; on macOS it also
# wraps a .app bundle. Bundles the built-in model (phloemetry/models) and the app
# logo/resources, and ships ONNX Runtime so model-based detection works offline in
# the packaged app. See docs/PACKAGING.md for signing/notarization/DMG steps.

import os
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

block_cipher = None
HERE = os.path.dirname(os.path.abspath(SPEC))     # packaging/
ROOT = os.path.dirname(HERE)                       # project root

# Read the app version straight from the package so the bundle metadata can never
# drift from phloemetry/version.py.
_ver: dict = {}
with open(os.path.join(ROOT, "phloemetry", "version.py"), encoding="utf-8") as _f:
    exec(_f.read(), _ver)
APP_VERSION = _ver.get("__version__", "0.0.0")

# scikit-image / scipy load some submodules dynamically; collect them.
hiddenimports = (
    collect_submodules("skimage")
    + collect_submodules("scipy")
    + collect_submodules("onnxruntime")
    + ["PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"]
    # The update check talks HTTPS to GitHub; a frozen Python on macOS has no
    # system certificate file, so certifi's bundle travels with the app
    # (PyInstaller's certifi hook collects cacert.pem once it is imported).
    + ["certifi"]
)

# Bundle the built-in model + logo, preserving the "phloemetry/" prefix so
# phloemetry.paths finds them under sys._MEIPASS in the frozen app.
datas = [
    (os.path.join(ROOT, "phloemetry", "models"), "phloemetry/models"),
    (os.path.join(ROOT, "phloemetry", "resources"), "phloemetry/resources"),
]
binaries = collect_dynamic_libs("onnxruntime")

# Trim Qt/ML modules we do not ship, to reduce bundle size.
excludes = [
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtMultimedia",
    "tkinter", "torch",           # training-only; inference uses onnxruntime
]

_ico = os.path.join(HERE, "icons", "Phloemetry.ico")
_icns = os.path.join(HERE, "icons", "Phloemetry.icns")

a = Analysis(
    # Use the launcher (not ui/app.py directly): the GUI module relies on
    # package-relative imports, which only work when it is imported as part of the
    # phloemetry package rather than run as the top-level __main__ script.
    [os.path.join(HERE, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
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
    icon=_ico if os.path.exists(_ico) else None,   # Windows .exe icon
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, name="Phloemetry",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Phloemetry.app",
        icon=_icns if os.path.exists(_icns) else None,
        bundle_identifier="org.phloemetry.app",
        info_plist={
            "CFBundleShortVersionString": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
