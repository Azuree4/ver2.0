from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from geometry.preview import draw_safe_region_preview
from geometry.safe_region import SafeRegionResult
from workpiece.models import Workpiece


class ImageView(QGraphicsView):
    """Image canvas with independent fit, zoom and pan state for each workspace tab."""

    design_dragged = Signal(object, object)
    max_zoom = 12.

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self.scene().addItem(self._item)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._bed_bounds = None
        self._has_image = False
        self._fit_mode = True
        self._fit_scale = 1.0
        self._source_image: np.ndarray | None = None
        self._workpieces: list[Workpiece] = []
        self._selected_id: str | None = None
        self._geometry_previews: list[SafeRegionResult] = []
        self._geometry_transformer = None
        self._show_geometry_previews = True
        self._press_position: QPoint | None = None
        self._dragged = False
        self._design_preview: list[np.ndarray] = []
        self._design_preview_bounds: QRectF | None = None
        self._design_drag_enabled = False
        self._design_drag_start = None
        self._design_drag_active = False

    @property
    def has_image(self) -> bool:
        return self._has_image

    @property
    def is_fitted(self) -> bool:
        return self._fit_mode

    def set_image(self, image: np.ndarray, *, fit: bool | None = None) -> None:
        """Replace the canvas pixels; by default only the first image is auto-fitted."""
        self._bed_bounds = None
        was_empty = not self._has_image
        self._source_image = image.copy()
        self._workpieces = []
        self._selected_id = None
        self._geometry_previews = []
        self._geometry_transformer = None
        self._design_preview = []
        self._design_preview_bounds = None
        self._design_drag_enabled = False
        self._render()
        if fit is True or (fit is None and was_empty):
            self.fit_image()

    def set_workpieces(
        self, workpieces: list[Workpiece], selected_id: str | None = None
    ) -> None:
        self._workpieces = list(workpieces)
        self._selected_id = selected_id
        self._render()

    def set_design_preview(self, contours, *, draggable: bool = False) -> None:
        self._design_preview = [
            (np.asarray(c[0], dtype=np.float64).reshape(-1, 2), bool(c[1]))
            if isinstance(c, tuple) and len(c) == 2 and isinstance(c[1], (bool, np.bool_))
            else (np.asarray(c, dtype=np.float64).reshape(-1, 2), True)
            for c in contours
        ]
        self._design_drag_enabled = bool(draggable and self._design_preview)
        if self._design_preview:
            points = np.vstack([contour for contour, _closed in self._design_preview])
            self._design_preview_bounds = QRectF(
                float(points[:, 0].min()), float(points[:, 1].min()),
                max(1.0, float(np.ptp(points[:, 0]))), max(1.0, float(np.ptp(points[:, 1]))),
            ).adjusted(-12, -12, 12, 12)
        else:
            self._design_preview_bounds = None
        self._render()

    def set_geometry_previews(
        self, results: list[SafeRegionResult], transformer, *, visible: bool = True
    ) -> None:
        self._geometry_previews = list(results)
        self._geometry_transformer = transformer
        self._show_geometry_previews = visible
        self._render()

    def set_geometry_visible(self, visible: bool) -> None:
        self._show_geometry_previews = visible
        self._render()

    def _render(self) -> None:
        if self._source_image is None:
            return
        canvas = self._source_image.copy()
        class_colors = {
            "vanh_khuyen": (0, 220, 255),
            "mo_bia": (0, 255, 0),
            "hinh_chu_nhat": (255, 160, 0),
        }
        for workpiece in self._workpieces:
            selected = workpiece.instance_id == self._selected_id
            color = (255, 0, 255) if selected else class_colors.get(
                workpiece.class_name, (180, 180, 180)
            )
            if workpiece.contour is not None:
                cv2.drawContours(canvas, [workpiece.contour], -1, color, 1, cv2.LINE_AA)
            for hole in workpiece.metadata.get("inner_contours_px", ()):
                cv2.drawContours(canvas, [np.asarray(hole)], -1, (0, 80, 255), 1, cv2.LINE_AA)
            if workpiece.center_xy_px is not None:
                center = tuple(round(v) for v in workpiece.center_xy_px)
                cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                if workpiece.axis_endpoints_xy_px is not None:
                    start, end = workpiece.axis_endpoints_xy_px
                    dx, dy = end[0] - start[0], end[1] - start[1]
                    y_end = (start[0] + dy, start[1] - dx)
                    cv2.arrowedLine(
                        canvas, tuple(round(v) for v in start),
                        tuple(round(v) for v in end), (255, 0, 255), 2,
                        tipLength=0.2,
                    )
                    cv2.arrowedLine(
                        canvas, tuple(round(v) for v in start),
                        tuple(round(v) for v in y_end), (255, 255, 0), 2,
                        tipLength=0.2,
                    )
            if workpiece.bbox_xyxy_px is not None:
                x1, y1, _, _ = (round(v) for v in workpiece.bbox_xyxy_px)
                label = f"{workpiece.instance_id} {workpiece.class_name}"
                if workpiece.status == "HOLE_UNVERIFIED":
                    label += " | HOLE UNVERIFIED"
                cv2.putText(
                    canvas, label, (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
                )

        if self._show_geometry_previews and self._geometry_transformer is not None:
            for result in self._geometry_previews:
                if result.valid:
                    canvas = draw_safe_region_preview(
                        canvas, result, self._geometry_transformer
                    )

        for contour, closed in self._design_preview:
            if len(contour) >= 2:
                points = np.rint(contour).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [points], closed, (38, 20, 33), 3, cv2.LINE_AA)
                cv2.polylines(canvas, [points], closed, (255, 255, 255), 1, cv2.LINE_AA)
        if self._design_drag_enabled and self._design_preview_bounds is not None:
            a = (round(self._design_preview_bounds.left()), round(self._design_preview_bounds.top()))
            b = (round(self._design_preview_bounds.right()), round(self._design_preview_bounds.bottom()))
            cv2.rectangle(canvas, a, b, (0, 200, 255), 1, cv2.LINE_AA)

        height, width = canvas.shape[:2]
        rgb = np.ascontiguousarray(canvas[:, :, ::-1])
        qimage = QImage(
            rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()
        self._item.setPixmap(QPixmap.fromImage(qimage))
        self.scene().setSceneRect(QRectF(0, 0, width, height))
        self._has_image = True

    def focus_bed(self, corners):
        if self._has_image:
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            bounds = QRectF(*lo, *(hi-lo)).intersected(self._item.boundingRect())
            if not bounds.isEmpty():
                self._bed_bounds = bounds
                self.fit_image()

    def fit_image(self) -> None:
        if not self._has_image:
            return
        bounds = self._bed_bounds or self._item.boundingRect()
        pad_x = bounds.width() * 0.025
        pad_y = bounds.height() * 0.025
        bounds = bounds.adjusted(-pad_x, -pad_y, pad_x, pad_y)
        self.resetTransform()
        self.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)
        self._fit_scale = max(self.transform().m11(), 1e-9)
        self._fit_mode = True

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_image or event.angleDelta().y() == 0:
            event.ignore()
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        current_scale = self.transform().m11()
        new_scale = min(max(current_scale * factor, self._fit_scale * 0.15), self._fit_scale * self.max_zoom)
        if abs(new_scale - current_scale) > 1e-9:
            self._fit_mode = False
            self.scale(new_scale / current_scale, new_scale / current_scale)
        event.accept()

    def mousePressEvent(self, event) -> None:
        scene_pos = self.mapToScene(event.position().toPoint())
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._design_drag_enabled
            and self._design_preview_bounds is not None
            and self._design_preview_bounds.contains(scene_pos)
        ):
            self._design_drag_active = True
            self._design_drag_start = scene_pos
            event.accept()
            return
        self._press_position = event.position().toPoint()
        self._dragged = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._design_drag_active:
            event.accept()
            return
        if (
            self._press_position is not None
            and (event.position().toPoint() - self._press_position).manhattanLength() >= 4
        ):
            self._dragged = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._design_drag_active:
            end = self.mapToScene(event.position().toPoint())
            start = self._design_drag_start
            self._design_drag_active = False
            self._design_drag_start = None
            if start is not None:
                self.design_dragged.emit((float(start.x()), float(start.y())), (float(end.x()), float(end.y())))
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if self._dragged:
            self._fit_mode = False
        self._press_position = None
        self._dragged = False

    def resizeEvent(self, event) -> None:
        center = self.mapToScene(self.viewport().rect().center()) if self._has_image else None
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_image()
        elif center is not None:
            self.centerOn(center)
