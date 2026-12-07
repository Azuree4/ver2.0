from __future__ import annotations
import numpy as np
import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView
from geometry.preview import draw_safe_region_preview
from geometry.safe_region import SafeRegionResult
from workpiece.models import Workpiece

class ImageView(QGraphicsView):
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
        self._source_image: np.ndarray | None = None
        self._workpieces: list[Workpiece] = []
        self._selected_id: str | None = None
        self._geometry_previews: list[SafeRegionResult] = []
        self._geometry_transformer = None

    def set_image(self, image: np.ndarray) -> None:
        self._source_image = image.copy()
        self._workpieces = []
        self._selected_id = None
        self._geometry_previews = []
        self._render()
        self.fit_image()

    def set_workpieces(self, workpieces: list[Workpiece], selected_id: str | None = None) -> None:
        self._workpieces = list(workpieces)
        self._selected_id = selected_id
        self._render()

    def set_geometry_previews(self, results: list[SafeRegionResult], transformer) -> None:
        """Show calibrated outer/inner contours and safe regions over the Workspace image."""
        self._geometry_previews = list(results)
        self._geometry_transformer = transformer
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
                    cv2.putText(canvas, "X", tuple(round(v) for v in end),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
                    cv2.putText(canvas, "Y", tuple(round(v) for v in y_end),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            if workpiece.bbox_xyxy_px is not None:
                x1, y1, _, _ = (round(v) for v in workpiece.bbox_xyxy_px)
                cv2.putText(
                    canvas, f"{workpiece.instance_id} {workpiece.class_name}",
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 1, cv2.LINE_AA,
                )

        if self._geometry_transformer is not None:
            for result in self._geometry_previews:
                if result.valid:
                    canvas = draw_safe_region_preview(
                        canvas, result, self._geometry_transformer
                    )

        height, width = canvas.shape[:2]
        rgb = np.ascontiguousarray(canvas[:, :, ::-1])
        qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._item.setPixmap(QPixmap.fromImage(qimage))
        self.scene().setSceneRect(self._item.boundingRect())
        self._has_image = True

    def fit_image(self) -> None:
        if self._has_image:
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit_image()

