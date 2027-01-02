"""Inspect the actual laser-on polylines of one fitted design layer."""
from collections import defaultdict

import numpy as np
from shapely import get_coordinates, get_parts, get_rings
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)


def area_path(geometry, project):
    """Project all rings together, preserving cutouts with Qt's odd-even rule."""
    rings = get_rings(get_parts(geometry))
    coords, indices = get_coordinates(rings, return_index=True)
    pixels = project(coords)
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for points in np.split(pixels, np.flatnonzero(np.diff(indices)) + 1):
        path.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        path.closeSubpath()
    return path


class StrokeView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(Qt.white)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.item = self.scene().addPath(QPainterPath())
        self.set_width(1.)
        self.fitted = True
        self.base_scale = 1.

    def set_width(self, width):
        pen = QPen(QColor("#111827"), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        pen.setCosmetic(True)
        self.item.setPen(pen)

    def fit(self):
        bounds = self.item.path().boundingRect()
        margin = max(bounds.width(), bounds.height(), .01) * .04
        bounds = bounds.adjusted(-margin, -margin, margin, margin)
        self.setSceneRect(bounds)
        self.fitInView(bounds, Qt.KeepAspectRatio)
        self.base_scale = self.transform().m11()
        self.fitted = True

    def zoom(self, factor):
        current = self.transform().m11()
        target = max(self.base_scale, min(current * factor, self.base_scale * 100))
        if target <= self.base_scale:
            self.fit()
        else:
            self.fitted = False
            self.scale(target / current, target / current)

    def wheelEvent(self, event):
        self.zoom(1.2 ** (event.angleDelta().y() / 120))
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted and not self.item.path().isEmpty():
            self.fit()


class EngravingDetails(QDialog):
    def __init__(self, result, jobs, preferred_piece, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Xem nét khắc")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.resize(900, 820)
        self.result = result
        self.strokes = defaultdict(list)
        for step in result.steps:
            if step.laser_expected_on:
                self.strokes[step.job_id].append(step)

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.layers = QComboBox()
        self.layers.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.layers.setMinimumContentsLength(20)
        self.jobs = {job.job_id: job for job in jobs if job.job_id in self.strokes}
        preferred = None
        for job in self.jobs.values():
            key = job.workpiece.instance_id
            layer = 2 if job.metadata.get("layer_key", "").endswith("::2") else 1
            kind = {"logo-outline": "Logo", "text-outline": "Chữ"}.get(
                job.design.metadata.get("format"), "Vector")
            name = " ".join(job.design.name.split())
            self.layers.addItem(f"{key} · Lớp {layer} · {kind} · {name}", job.job_id)
            if key == preferred_piece and (kind == "Logo" or preferred is None):
                preferred = self.layers.count() - 1
        self.layers.setCurrentIndex(preferred or 0)
        row.addWidget(self.layers, 1)
        self.machine_angle = QCheckBox("Theo góc máy")
        row.addWidget(self.machine_angle)
        self.scan_lines = QCheckBox("Đường quét")
        self.scan_lines.setToolTip("Xem từng đoạn laser bật thay cho vùng khắc màu trắng")
        row.addWidget(self.scan_lines)
        self.width = QComboBox()
        for width in (0.7, 1., 1.5, 2.):
            self.width.addItem(f"{width:g} px", width)
        self.width.setCurrentIndex(1)
        self.width.setToolTip("Độ dày hiển thị nét khắc")
        row.addWidget(self.width)
        self.view = StrokeView()
        for title, action in (("−", lambda: self.view.zoom(.8)), ("+", lambda: self.view.zoom(1.25)),
                              ("Vừa khung", self.view.fit)):
            button = QPushButton(title)
            button.setAutoDefault(False)
            if len(title) == 1:
                button.setFixedWidth(32)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(self.view, 1)
        self.info = QLabel()
        layout.addWidget(self.info)
        self.layers.currentIndexChanged.connect(self._show_layer)
        self.machine_angle.toggled.connect(self._show_layer)
        self.scan_lines.toggled.connect(self._show_layer)
        self.width.currentIndexChanged.connect(lambda: self.view.set_width(self.width.currentData()))
        self._show_layer()

    def _show_layer(self):
        job = self.jobs[self.layers.currentData()]
        steps = self.strokes[job.job_id]
        area = self.result.fill_regions.get(job.job_id)
        self.scan_lines.setEnabled(area is not None)
        filled = area is not None and not self.scan_lines.isChecked()
        self.width.setEnabled(not filled)
        if filled:
            path = area_path(area, lambda xy: xy * [1., -1.])
            self.view.setBackgroundBrush(QColor("#192538"))
            self.view.item.setBrush(Qt.white)
            self.view.item.setPen(QPen(Qt.NoPen))
        else:
            self.view.setBackgroundBrush(Qt.white)
            self.view.item.setBrush(Qt.NoBrush)
            self.view.set_width(self.width.currentData())
            path = QPainterPath()
            for step in steps:
                path.addPolygon(QPolygonF([QPointF(x, -y) for x, y in step.path_xy_mm]))
        if not self.machine_angle.isChecked():
            path = QTransform().rotate(job.workpiece.angle_deg or 0.).map(path)
        self.view.item.setPath(path)
        self.view.fit()
        length = sum(step.length_mm for step in steps)
        mode = "Trắng = vùng khắc" if filled else "Đường laser bật"
        pitch = f" · bước ≤ {self.result.line_interval_mm:g} mm" if area is not None else ""
        self.info.setText(f"{mode}{pitch} · {len(steps)} đoạn · {length:.2f} mm · {job.passes} lượt"
                          "     Lăn chuột để phóng to. Esc để đóng.")
