from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QImage, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from geometry.preview import draw_safe_region_preview
from geometry.safe_region import SafeRegionResult
from workpiece.models import Workpiece


class ImageView(QGraphicsView):
    """Image canvas with independent fit, zoom and pan state for each workspace tab."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self.scene().addItem(self._item)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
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

    @property
    def has_image(self) -> bool:
        return self._has_image

    @property
    def is_fitted(self) -> bool:
        return self._fit_mode

    def set_image(self, image: np.ndarray, *, fit: bool | None = None) -> None:
        """Replace the canvas pixels; by default only the first image is auto-fitted."""
        was_empty = not self._has_image
        self._source_image = image.copy()
        self._workpieces = []
        self._selected_id = None
        self._geometry_previews = []
        self._geometry_transformer = None
        self._render()
        if fit is True or (fit is None and was_empty):
            self.fit_image()

    def set_workpieces(
        self, workpieces: list[Workpiece], selected_id: str | None = None
    ) -> None:
        self._workpieces = list(workpieces)
        self._selected_id = selected_id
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
                cv2.drawContours(canvas, [workpiece.contour], -1, color, 2)
            for hole in workpiece.metadata.get("inner_contours_px", ()):
                cv2.drawContours(canvas, [np.asarray(hole)], -1, (0, 80, 255), 2)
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

        height, width = canvas.shape[:2]
        rgb = np.ascontiguousarray(canvas[:, :, ::-1])
        qimage = QImage(
            rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()
        self._item.setPixmap(QPixmap.fromImage(qimage))
        self.scene().setSceneRect(QRectF(0, 0, width, height))
        self._has_image = True

    def fit_image(self) -> None:
        if not self._has_image:
            return
        bounds = self._item.boundingRect()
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
        new_scale = min(max(current_scale * factor, self._fit_scale * 0.15), self._fit_scale * 12.0)
        if abs(new_scale - current_scale) > 1e-9:
            self._fit_mode = False
            self.scale(new_scale / current_scale, new_scale / current_scale)
        event.accept()

    def mousePressEvent(self, event) -> None:
        self._press_position = event.position().toPoint()
        self._dragged = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if (
            self._press_position is not None
            and (event.position().toPoint() - self._press_position).manhattanLength() >= 4
        ):
            self._dragged = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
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
