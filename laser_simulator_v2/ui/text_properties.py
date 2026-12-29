from pathlib import Path
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QPlainTextEdit, QPushButton)


def number(minimum, maximum, decimals=3):
    widget = QDoubleSpinBox()
    widget.setDecimals(decimals)
    widget.setRange(minimum, maximum)
    widget.setKeyboardTracking(False)
    return widget


class TextProperties(QGroupBox):
    changed = Signal(dict)

    def __init__(self):
        super().__init__("Text")
        form = QFormLayout(self)
        self.content = QPlainTextEdit()
        self.content.setMaximumHeight(60)
        self.font = QPushButton()
        self.font.clicked.connect(self.choose_font)
        self.size = number(.1, 1000)
        self.spacing = number(0, 100)
        self.leading = number(.1, 20)
        self.case = QComboBox()
        self.case.addItems(["Original", "TT", "tt", "Tt"])
        self.align = QComboBox()
        self.align.addItems(["Left", "Center", "Right"])
        self.styles = [QCheckBox(name) for name in ("Bold", "Italic", "Underline")]
        row = QHBoxLayout()
        for style in self.styles:
            row.addWidget(style)
            style.toggled.connect(self.publish)
        form.addRow("Content", self.content)
        form.addRow("Font", self.font)
        form.addRow("Font size (mm)", self.size)
        form.addRow(row)
        form.addRow("Case", self.case)
        form.addRow("Character gap (mm)", self.spacing)
        form.addRow("Line spacing (×)", self.leading)
        form.addRow("Alignment", self.align)
        self.content.textChanged.connect(self.publish)
        for spin in (self.size, self.spacing, self.leading):
            spin.valueChanged.connect(self.publish)
        for combo in (self.case, self.align):
            combo.currentIndexChanged.connect(self.publish)
        self.setVisible(False)

    def bind(self, design):
        meta = design.metadata if design else {}
        is_text = meta.get("format") == "text-outline"
        self.setVisible(is_text)
        if not is_text:
            return
        self.blockSignals(True)
        self.font_path = meta["font_path"]
        self.font.setText(Path(self.font_path).stem)
        if self.content.toPlainText() != meta["text"]:
            self.content.setPlainText(meta["text"])
        self.size.setValue(meta["font_size_mm"])
        self.spacing.setValue(meta.get("letter_spacing_mm", 0))
        self.leading.setValue(meta.get("line_spacing", 1.2))
        self.case.setCurrentText(meta.get("case", "Original"))
        self.align.setCurrentText(meta.get("alignment", "Left"))
        for widget in self.styles:
            widget.setChecked(meta.get(widget.text().lower(), False))
        self.blockSignals(False)

    def choose_font(self):
        path, _ = QFileDialog.getOpenFileName(self, "Font", self.font_path, "Fonts (*.ttf *.otf)")
        if path:
            self.font_path = path
            self.font.setText(Path(path).stem)
            self.publish()

    def publish(self, *_):
        if not self.signalsBlocked():
            self.changed.emit(dict(text=self.content.toPlainText(), font_path=self.font_path,
                                   font_size_mm=self.size.value(), line_spacing=self.leading.value(),
                                   letter_spacing_mm=self.spacing.value(), alignment=self.align.currentText(),
                                   case=self.case.currentText(),
                                   **{w.text().lower(): w.isChecked() for w in self.styles}))
