"""Application entry point.

Run with ``phloemetry-gui`` (installed script) or ``python -m phloemetry.ui.app``.
Kept deliberately tiny: it constructs the QApplication and shows the main window.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    # Import PySide6 lazily so the core/CLI never require a GUI toolkit.
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:  # pragma: no cover - environment dependent
        sys.stderr.write(
            "PySide6 is not installed. Install the GUI extra:\n"
            "    pip install 'phloemetry[gui]'   (or)   pip install PySide6\n"
            f"({e})\n")
        return 1

    from PySide6.QtGui import QIcon

    from ..paths import logo_path
    from .main_window import MainWindow
    from .theme import DARK_QSS

    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setApplicationName("Phloemetry")
    app.setOrganizationName("Phloemetry")
    app.setStyleSheet(DARK_QSS)
    if logo_path().exists():
        app.setWindowIcon(QIcon(str(logo_path())))
    win = MainWindow()
    win.show()
    # Once a day, and only if the user has not switched it off (Help menu).
    win.schedule_update_check()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
