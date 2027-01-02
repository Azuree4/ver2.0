from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from simulation.playback import Timeline
from ui.engraving_details import area_path
from ui.image_view import ImageView

RAPID = "#1266ae"
ENGRAVE = "#cd303b"


class SimulationView(ImageView):
    """One simulation timeline with machine and calibrated camera backgrounds."""
    selected = Signal(object)
    max_zoom = 100.

    def __init__(self, workspace):
        super().__init__()
        self.workspace = workspace
        self.timeline = None
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.controls = QWidget()
        layout = QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        self.algorithm = QComboBox()
        self.algorithm.currentIndexChanged.connect(self._select)
        self.mode = QComboBox()
        self.mode.addItems(["Machine View", "Camera View"])
        self.mode.currentIndexChanged.connect(self._switch_view)
        selectors = QHBoxLayout()
        selectors.addWidget(self.mode)
        selectors.addWidget(self.algorithm, 1)
        self.details = QPushButton("Xem nét khắc")
        self.details.setToolTip("Phóng to vùng khắc màu trắng hoặc kiểm tra từng đường quét")
        selectors.addWidget(self.details)
        layout.addLayout(selectors)
        row = QHBoxLayout()
        self.play = QPushButton("Phát")
        self.play.clicked.connect(self._toggle)
        self.reset = QPushButton("Về đầu")
        self.reset.clicked.connect(self._reset)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.valueChanged.connect(self._scrub)
        self.speed = QComboBox()
        for speed in (.25, .5, 1, 2, 5, 10, 25, 50):
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(2)
        for widget in (self.play, self.reset, self.slider, self.speed):
            row.addWidget(widget)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        info = QHBoxLayout()
        info.addWidget(self.status, 1)
        self.only_strokes = QCheckBox("Chỉ nét khắc")
        self.only_strokes.setToolTip("Hiện toàn bộ nét, ẩn đường chạy không, số phôi và đầu laser")
        self.only_strokes.toggled.connect(self._toggle_strokes)
        info.addWidget(self.only_strokes)
        self.show_rapid = QCheckBox("Chạy không")
        self.show_rapid.setStyleSheet(f"color: {RAPID}; font-weight: bold")
        self.show_rapid.setChecked(True)
        self.show_rapid.setToolTip("Hiện đường nét đứt khi laser tắt")
        self.show_rapid.toggled.connect(lambda: self.viewport().update())
        info.addWidget(self.show_rapid)
        self.legend = QLabel(f"<b style='color:{ENGRAVE}'>Đỏ · Đã khắc</b>")
        info.addWidget(self.legend)
        layout.addLayout(info)
        self.clear_plan()

    def clear_plan(self):
        self.pause()
        self.timeline = None
        self.algorithm.clear()
        self.results = []
        self.regions = {}
        self.camera = self.camera_image = None
        self.camera_regions = {}
        self.camera_paths = []
        self.paths = []
        self.areas = {}
        self.area_end = {}
        self.scanned = {}
        self.channels = []
        self.planned = self.completed = None
        self.controls.setEnabled(False)
        self.status.setText("Gán thiết kế cho các phôi hợp lệ, chạy Auto Fit All rồi chọn Simulation.")
        self.viewport().update()

    @property
    def camera_active(self):
        return self.mode.currentIndex() == 1 and self.camera is not None

    def set_plans(self, results, regions, show_regions, *, camera=None, image=None, camera_regions=None):
        self.clear_plan()
        self.results = results
        self.regions = regions
        self.camera = camera if image is not None else None
        self.camera_image = image
        self.mode.setEnabled(self.camera is not None)
        if self.camera is None:
            self.mode.setCurrentIndex(0)
        self.camera_regions = camera_regions or {}
        self.show_regions = show_regions
        self._background()
        self.controls.setEnabled(True)
        for result in results:
            self.algorithm.addItem(
                f"{result.algorithm}   ·   Chạy không {result.rapid_mm:.2f} mm   ·   "
                f"Khắc {result.engraving_mm:.2f} mm   ·   {result.duration_s:.2f} s")

    def _background(self):
        if self.camera_active:
            self.set_image(self.camera_image, fit=True)
            w, h = self.workspace.width_mm, self.workspace.height_mm
            corners = self.camera.mapper.machine_to_pixel([(0, 0), (w, 0), (w, h), (0, h)])
            self.focus_bed(corners)
        else:
            self.set_image(self.workspace.render(self.regions.values(), show_safe_regions=self.show_regions),
                           fit=True)

    def set_regions_visible(self, visible, camera_regions=None):
        self.show_regions = visible
        self.camera_regions = camera_regions or {}
        if self.camera_active:
            self.viewport().update()
        else:
            self.set_image(self.workspace.render(self.regions.values(), show_safe_regions=visible))

    def _switch_view(self):
        if self.timeline is None:
            return
        self._background()
        self._project_plan(self.results[self.algorithm.currentIndex()])
        self.seek(self.elapsed)
        self.last_tick = monotonic()

    def _select(self, index):
        if index < 0:
            return
        result = self.results[index]
        self.timeline = Timeline(result)
        self.algorithm.setToolTip(" → ".join(result.workpiece_order))
        self._project_plan(result)
        self._reset()
        self.selected.emit(result)

    def _project_plan(self, result):
        self.labels = []
        for n, key in enumerate(result.workpiece_order, 1):
            left, _, right, top = self.regions[key].outer_contour.bounds
            anchor = ((left + right) / 2, top)
            xy = (self.camera.point(anchor, self.camera.heights[key]) if self.camera_active
                  else self.workspace.to_canvas(anchor))
            self.labels.append((key, str(n), QPointF(*xy)))
        self.paths = []
        self.camera_paths = []
        previous_height = 0.
        self.planned = [QPainterPath(), QPainterPath()]
        self.areas = {}
        self.area_end = {}
        self.channels = []
        self.pitch = result.line_interval_mm * self.workspace.pixels / max(
            self.workspace.width_mm, self.workspace.height_mm)
        if self.camera_active:
            self.pitch = result.line_interval_mm * self._bed_bounds.width() / self.workspace.width_mm
        for i, step in enumerate(result.steps):
            job = step.job_id
            if job in result.fill_regions and job not in self.areas:
                project = self.workspace.to_canvas
                if self.camera_active:
                    height = self.camera.heights[step.workpiece_id]
                    project = lambda xy, z=height: self.camera.mapper.machine_to_pixel(xy, thickness_mm=z)
                self.areas[job] = area_path(result.fill_regions[job], project)
            if self.camera_active:
                path = self.camera.path(step, previous_height)
                self.camera_paths.append(path)
                previous_height = path.end_height
                coords = path.pixels
            else:
                coords = self.workspace.to_canvas(step.path_xy_mm)
            points = QPolygonF([QPointF(x, y) for x, y in coords])
            self.paths.append(points)
            # Keep dense internal jumps out of the overview. Show them live as the head moves.
            if job in self.areas and step.laser_expected_on:
                self.area_end[job] = i
                channel = None
            elif job in self.areas and i and result.steps[i-1].job_id == job:
                channel = None
            else:
                channel = int(step.laser_expected_on)
                self.planned[channel].addPolygon(points)
            self.channels.append(channel)
        self._clear_progress()

    def _clear_progress(self):
        self.completed = [QPainterPath(), QPainterPath()]
        self.scanned = {job: QPainterPath() for job in self.areas}
        self.done = 0

    def pause(self):
        self.timer.stop()
        self.play.setText("Phát")

    def _toggle_strokes(self, enabled):
        self.legend.setVisible(not enabled)
        self.show_rapid.setVisible(not enabled)
        self.viewport().update()

    def _reset(self):
        self.pause()
        self.seek(0.)

    def _toggle(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.elapsed >= self.timeline.duration:
            self._reset()
        self.last_tick = monotonic()
        self.timer.start()
        self.play.setText("Tạm dừng")

    def _tick(self):
        now = monotonic()
        delta = now - self.last_tick
        self.last_tick = now
        self.seek(self.elapsed + delta * self.speed.currentData())

    def _scrub(self, value):
        self.pause()
        self.seek(self.timeline.duration * (value / self.slider.maximum()))

    def seek(self, seconds):
        self.elapsed = min(self.timeline.duration, max(0., seconds))
        self.frame = frame = self.timeline.at(self.elapsed)
        if self.done > frame.step_index:
            self._clear_progress()
        steps = self.timeline.steps
        while self.done < frame.step_index:
            channel = self.channels[self.done]
            step = steps[self.done]
            if channel is not None:
                self.completed[channel].addPolygon(self.paths[self.done])
            elif step.laser_expected_on:
                self.scanned[step.job_id].addPolygon(self.paths[self.done])
            self.done += 1
        finished = self.done == len(steps)
        if finished:
            self.pause()
        self.active = steps[min(self.done, len(steps)-1)].workpiece_id
        if self.camera_active:
            if finished:
                self.head = self.paths[-1].last()
            else:
                start = self.timeline.ends[self.done-1] if self.done else 0.
                travel = (self.elapsed - start) * steps[self.done].speed_mm_s
                xy, self.prefix = self.camera.cursor(self.camera_paths[self.done], frame.xy_mm, travel)
                self.head = QPointF(*xy)
        else:
            self.head = QPointF(*self.workspace.to_canvas(frame.xy_mm))
            self.prefix = frame.segment_index + 1
        self.slider.blockSignals(True)
        self.slider.setValue(round(self.slider.maximum() * self.elapsed / self.timeline.duration))
        self.slider.blockSignals(False)
        x, y = frame.xy_mm
        color = ENGRAVE if frame.laser_on else RAPID
        self.status.setText(
            f"<b style='color:{color}'>Laser {'BẬT' if frame.laser_on else 'TẮT'}</b>"
            f" · {self.active} · X {x:.2f} · Y {y:.2f} mm · {self.elapsed:.2f} / {self.timeline.duration:.2f} s"
            + (" · Hoàn tất" if finished else ""))
        self.viewport().update()

    def _draw_areas(self, painter):
        painter.save()
        border = QPen(QColor("#263549"), .65)
        border.setCosmetic(True)
        for job, shape in self.areas.items():
            complete = self.done > self.area_end[job]
            painter.setPen(border)
            painter.setBrush(QColor(ENGRAVE) if complete and not self.only_strokes.isChecked() else Qt.white)
            painter.drawPath(shape)
            if complete or self.only_strokes.isChecked():
                continue
            step = self.timeline.steps[self.done]
            if step.job_id != job:
                continue
            # Draw only the traversed scan spans, clipped to the artwork, including holes.
            painter.save()
            painter.setClipPath(shape, Qt.IntersectClip)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(ENGRAVE), self.pitch * 1.02, Qt.SolidLine, Qt.FlatCap))
            painter.drawPath(self.scanned[job])
            if step.laser_expected_on:
                part = self.paths[self.done].mid(0, self.prefix)
                part.append(self.head)
                painter.drawPolyline(part)
            painter.restore()
        painter.restore()

    def drawForeground(self, painter, rect):
        if not self.timeline:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if self.only_strokes.isChecked():
            self._draw_areas(painter)
            if self.camera_active:
                outline = QPen(QColor(255, 255, 255, 205), 2.4)
                outline.setCosmetic(True)
                painter.setPen(outline)
                painter.drawPath(self.planned[1])
            pen = QPen(QColor("#871025"), 1., Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(self.planned[1])
            painter.restore()
            return
        if self.camera_active and self.show_regions:
            painter.setPen(QPen(QColor("#59f2a4"), 0))
            painter.setBrush(QColor(45, 190, 109, 28))
            for path in self.camera_regions.values():
                painter.drawPath(path)
            painter.setBrush(Qt.NoBrush)
        self._draw_areas(painter)
        if self.camera_active:
            # Keep blue rapids and red contours visible over dark or patterned stock.
            halo = QPen(QColor(255, 255, 255, 165), 2.6)
            halo.setCosmetic(True)
            painter.setPen(halo)
            painter.drawPath(self.planned[1])
            if self.show_rapid.isChecked():
                halo.setDashPattern([1.54, .77])
                painter.setPen(halo)
                painter.drawPath(self.planned[0])
        for on, color in enumerate((RAPID, ENGRAVE)):
            if not on and not self.show_rapid.isChecked():
                continue
            pen = QPen(QColor(color), 1.15 if on else 1., Qt.SolidLine if on else Qt.DashLine,
                       Qt.RoundCap, Qt.RoundJoin)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setOpacity(.67 if on else .42)
            painter.drawPath(self.planned[on])
            painter.setOpacity(1.)
            painter.drawPath(self.completed[on])
            if (self.done < len(self.paths) and self.frame.laser_on == on
                    and (not on or self.channels[self.done] is not None)):
                part = self.paths[self.done].mid(0, self.prefix)
                part.append(self.head)
                painter.drawPolyline(part)

        transform = painter.worldTransform()
        painter.resetTransform()
        for key, number, point in self.labels:
            center = transform.map(point) - QPointF(0, 12)
            painter.setBrush(QColor("#16775f" if key == self.active else "#334155"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(center, 10, 10)
            painter.setPen(Qt.white)
            painter.drawText(QRectF(center.x()-10, center.y()-10, 20, 20), Qt.AlignCenter, number)
        center = transform.map(self.head)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(Qt.white, 3.5))
        painter.drawEllipse(center, 7, 7)
        painter.setPen(QPen(QColor(ENGRAVE if self.frame.laser_on else RAPID), 2))
        painter.drawEllipse(center, 7, 7)
        painter.drawPoint(center)
        painter.restore()
