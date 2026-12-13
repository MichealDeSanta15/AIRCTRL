"""Dark theme. Deliberately restrained: this is a tool people stare at while moving."""

QSS = """
* {
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: #d7dde8;
}
QWidget { background: #0e1013; }

QMainWindow, QDialog { background: #0e1013; }

QTabWidget::pane { border: 1px solid #1e242c; border-radius: 8px; background: #12151a; }
QTabBar::tab {
    background: transparent; padding: 9px 16px; margin-right: 4px;
    border-radius: 6px; color: #79838f;
}
QTabBar::tab:selected { background: #1a2028; color: #e8eef7; }
QTabBar::tab:hover     { color: #b9c3d0; }

QPushButton {
    background: #1b222b; border: 1px solid #28313c; border-radius: 7px;
    padding: 7px 14px; color: #cfd8e3;
}
QPushButton:hover   { background: #232c37; border-color: #35414e; }
QPushButton:pressed { background: #171d24; }
QPushButton:checked { background: #1d3a52; border-color: #2d6b96; color: #cfe9ff; }
QPushButton:disabled { color: #4d5661; border-color: #1c2229; background: #14181d; }

QPushButton#primary {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #2b6f9e, stop:1 #1f5678);
    border: 1px solid #3f8cc0; color: #f0f8ff; font-weight: 600;
}
QPushButton#primary:hover { background: #3480b4; }
QPushButton#danger {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #8e3131, stop:1 #6d2424);
    border: 1px solid #b04a4a; color: #ffe9e9; font-weight: 600;
}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background: #161b21; border: 1px solid #232c36; border-radius: 6px;
    padding: 5px 8px; selection-background-color: #2b6f9e;
}
QComboBox::drop-down { border: none; width: 18px; }
QComboBox QAbstractItemView {
    background: #161b21; border: 1px solid #28313c; selection-background-color: #24455e;
}

QGroupBox {
    border: 1px solid #1e242c; border-radius: 8px; margin-top: 14px;
    padding-top: 10px; background: #12151a;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 12px; padding: 0 5px;
    color: #8894a3; font-weight: 600; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.6px;
}

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px; }
QScrollBar::handle:vertical { background: #2a333e; border-radius: 4px; min-height: 26px; }
QScrollBar::handle:vertical:hover { background: #3a4653; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 2px; }
QScrollBar::handle:horizontal { background: #2a333e; border-radius: 4px; min-width: 26px; }

QListWidget {
    background: #12151a; border: 1px solid #1e242c; border-radius: 7px;
    padding: 4px; outline: none;
}
QListWidget::item { padding: 6px 8px; border-radius: 5px; }
QListWidget::item:selected { background: #1d3a52; color: #cfe9ff; }
QListWidget::item:hover { background: #1a2028; }

QCheckBox::indicator {
    width: 15px; height: 15px; border: 1px solid #2f3a46; border-radius: 3px;
    background: #161b21;
}
QCheckBox::indicator:checked { background: #2b6f9e; border-color: #3f8cc0; }
QSlider::groove:horizontal { height: 4px; background: #222b34; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #4f93c4; width: 13px; margin: -5px 0; border-radius: 6px;
}
QSlider::sub-page:horizontal { background: #2b6f9e; border-radius: 2px; }

QLabel#h1 { font-size: 19px; font-weight: 700; color: #eaf1fa; }
QLabel#h2 { font-size: 14px; font-weight: 600; color: #dbe4ef; }
QLabel#dim { color: #6f7a87; }
QLabel#mono { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 12px; }
QLabel#pill {
    background: #182029; border: 1px solid #263140; border-radius: 10px;
    padding: 2px 9px; color: #9fb0c2; font-size: 11px;
}
QLabel#pillOk { background: #14301f; border: 1px solid #2a6b41; color: #7ee0a0;
    border-radius: 10px; padding: 2px 9px; font-size: 11px; }
QLabel#pillWarn { background: #33270f; border: 1px solid #6b5426; color: #e8c069;
    border-radius: 10px; padding: 2px 9px; font-size: 11px; }
QLabel#pillErr { background: #331414; border: 1px solid #6b2a2a; color: #e88a8a;
    border-radius: 10px; padding: 2px 9px; font-size: 11px; }

QSplitter::handle { background: #0e1013; }
QFrame#card {
    background: #12151a; border: 1px solid #1e242c; border-radius: 9px;
}
QFrame#divider { background: #1b212a; max-height: 1px; }

QStatusBar { background: #0b0d10; color: #79838f; border-top: 1px solid #1a2027; }
QToolTip {
    background: #171d24; color: #d7dde8; border: 1px solid #2b3540;
    border-radius: 5px; padding: 5px 7px;
}
"""
