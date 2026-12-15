"""Dark professional Qt stylesheet.

Palette (from the design guidance): deep navy surfaces, blue primary, green
accent, amber for the sieve-tube. Chosen for a low-eye-strain scientific tool with
WCAG-AA text contrast. Applied app-wide via ``app.setStyleSheet``.
"""

# Semantic tokens
BG = "#0F141A"
SURFACE = "#171C24"
SURFACE_2 = "#1E2530"
BORDER = "#2A323D"
TEXT = "#D7DEE8"
MUTED = "#8A94A6"
PRIMARY = "#2563EB"
ACCENT = "#059669"
DANGER = "#DC2626"
TUBE = "#E0A21E"

DARK_QSS = f"""
* {{ font-family: "Inter", "Segoe UI", -apple-system, "Helvetica Neue", sans-serif; }}
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}

QToolBar {{ background: {SURFACE}; border: none; spacing: 4px; padding: 6px; }}
QToolBar#ToolRail {{ border-right: 1px solid {BORDER}; }}
QToolButton {{
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 6px; margin: 1px;
}}
QToolButton:hover {{ background: {SURFACE_2}; border-color: {BORDER}; }}
QToolButton:checked {{ background: {PRIMARY}; border-color: {PRIMARY}; }}
QToolButton:pressed {{ background: {SURFACE_2}; }}
/* Keyboard focus is shown the same way everywhere: a primary-blue border. */
QToolButton:focus {{ border-color: {PRIMARY}; }}

QDockWidget {{ titlebar-close-icon: none; color: {TEXT}; }}
QDockWidget::title {{
    background: {SURFACE}; padding: 7px 10px; border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}

QTabWidget::pane {{ border: 1px solid {BORDER}; background: {SURFACE}; }}
QTabBar::tab {{
    background: {SURFACE}; color: {MUTED}; padding: 7px 14px; border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {PRIMARY}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

QGroupBox {{
    border: 1px solid {BORDER}; border-radius: 8px; margin-top: 12px; padding: 8px;
    font-weight: 600;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}

QPushButton {{
    background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 7px 12px; font-weight: 600;
}}
QPushButton:hover {{ border-color: {PRIMARY}; }}
QPushButton:focus {{ border-color: {PRIMARY}; outline: none; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: {MUTED}; border-color: {BORDER}; background: {SURFACE}; }}
QPushButton#Primary {{ background: {PRIMARY}; border-color: {PRIMARY}; color: white; }}
QPushButton#Primary:hover {{ background: #1D4ED8; }}

QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 6px; padding: 4px 8px; min-height: 26px;
}}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {{
    border-color: {PRIMARY};
}}
/* Larger, easier-to-hit spin buttons + arrows. */
QDoubleSpinBox, QSpinBox {{ padding-right: 26px; }}
QDoubleSpinBox::up-button, QSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    width: 24px; height: 16px; background: {BORDER};
    border-top-right-radius: 6px; margin: 1px;
}}
QDoubleSpinBox::down-button, QSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 24px; height: 16px; background: {BORDER};
    border-bottom-right-radius: 6px; margin: 1px;
}}
QDoubleSpinBox::up-button:hover, QSpinBox::up-button:hover,
QDoubleSpinBox::down-button:hover, QSpinBox::down-button:hover {{ background: {PRIMARY}; }}
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{
    image: none; width: 0; height: 0;
    border-left: 6px solid transparent; border-right: 6px solid transparent;
    border-bottom: 8px solid {TEXT};
}}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{
    image: none; width: 0; height: 0;
    border-left: 6px solid transparent; border-right: 6px solid transparent;
    border-top: 8px solid {TEXT};
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE_2}; color: {TEXT}; selection-background-color: {PRIMARY};
    border: 1px solid {BORDER};
}}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 1px solid {BORDER}; border-radius: 4px;
    background: {SURFACE_2};
}}
QCheckBox::indicator:checked {{ background: {PRIMARY}; border-color: {PRIMARY}; }}
QCheckBox::indicator:hover, QCheckBox:focus::indicator {{ border-color: {PRIMARY}; }}
QCheckBox:disabled {{ color: {MUTED}; }}

QTableWidget {{
    background: {SURFACE}; alternate-background-color: {SURFACE_2};
    gridline-color: {BORDER}; border: 1px solid {BORDER}; border-radius: 6px;
}}
QHeaderView::section {{
    background: {SURFACE_2}; color: {MUTED}; padding: 5px; border: none;
    border-bottom: 1px solid {BORDER}; font-weight: 600;
}}
QTableWidget::item {{ padding: 2px 6px; }}
QTableWidget::item:hover {{ background: {BORDER}; }}
QTableWidget::item:selected {{ background: {PRIMARY}; color: white; }}
QTableWidget QTableCornerButton::section {{ background: {SURFACE_2}; border: none; }}

QMenu {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {PRIMARY}; color: white; }}
QMenuBar {{ background: {SURFACE}; color: {TEXT}; }}
QMenuBar::item:selected {{ background: {SURFACE_2}; }}

QStatusBar {{ background: {SURFACE}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QLabel {{ background: transparent; }}
QScrollBar:vertical {{ background: {BG}; width: 12px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 6px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {MUTED}; }}
QScrollBar:horizontal {{ background: {BG}; height: 12px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 6px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
"""
