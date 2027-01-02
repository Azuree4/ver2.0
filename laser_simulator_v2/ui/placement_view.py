from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from ui.image_view import ImageView


def painter_path(contours):
    path = QPainterPath()
    for points, closed in contours:
        if not len(points):
            continue
        polygon = QPolygonF([QPointF(*point) for point in points])
        path.moveTo(polygon[0])
        for point in list(polygon)[1:]:
            path.lineTo(point)
        if closed:
            path.closeSubpath()
    return path


class PlacementView(ImageView):
    selected = Signal(str)
    removed = Signal(str)
    manipulated = Signal(str, str, object, object)

    def __init__(self):
        super().__init__()
        self.overlays = {}
        self.filled = set()
        self.regions = {}
        self.active = None
        self.gesture = None

    def set_overlay(self, key, contours, corners, valid, *, filled=False):
        if filled:
            self.filled.add(key)
        else:
            self.filled.discard(key)
        self.overlays[key] = (painter_path(contours), QPolygonF([QPointF(*p) for p in corners]), valid)
        self.viewport().update()

    def handles(self, polygon):
        outline = list(self.viewportTransform().map(polygon))
        corners = outline[::len(outline) // 4]
        center = sum(corners, QPointF()) / 4
        edges = [(a + b) / 2 for a, b in zip(corners, corners[1:] + corners[:1])]
        top = min(edges, key=lambda p: p.y())
        if len(outline) > 4:
            top = outline[len(outline) // 8]
            center = (top + outline[5 * len(outline) // 8]) / 2
        left = min(corners, key=lambda p: p.x() + p.y())

        def extend(point, distance):
            direction = point - center
            length = (direction.x() ** 2 + direction.y() ** 2) ** .5
            return point + direction * (distance / max(length, 1e-6))
        return corners, top, extend(top, 25), extend(left, 20)

    def drawForeground(self, painter, rect):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for path in self.regions.values():
            painter.setPen(QPen(QColor("#39bd78"), 0))
            painter.setBrush(QColor(45, 190, 109, 28))
            painter.drawPath(path)
        for key, (path, polygon, valid) in self.overlays.items():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            halo = QPen(QColor("#211426"), 2.8)
            halo.setCosmetic(True)
            painter.setPen(halo)
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#ffffff"), 0))
            if key in self.filled:
                painter.setBrush(Qt.GlobalColor.white)

            painter.drawPath(path)
        if self.active in self.overlays:
            _, polygon, valid = self.overlays[self.active]
            corners, top, rotate, delete = self.handles(polygon)
            painter.resetTransform()
            painter.setPen(QPen(QColor("#219963" if valid else "#e43142"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(self.viewportTransform().map(polygon))
            painter.drawLine(top, rotate)
            painter.setBrush(Qt.GlobalColor.white)
            for point in [*corners, rotate]:
                painter.drawEllipse(point, 4.5, 4.5)
            painter.setBrush(QColor("#bd3441"))
            painter.drawEllipse(delete, 7, 7)
            painter.setPen(Qt.GlobalColor.white)
            painter.drawLine(delete - QPointF(3, 3), delete + QPointF(3, 3))
            painter.drawLine(delete - QPointF(-3, 3), delete + QPointF(-3, 3))
        painter.restore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            point = event.position()
            scene = self.mapToScene(point.toPoint())
            for key in sorted(self.overlays, key=lambda k: k != self.active):
                _, polygon, _ = self.overlays[key]
                mode = None
                if key == self.active:
                    corners, _, rotate, delete = self.handles(polygon)
                    def near(p):
                        return (point - p).manhattanLength() <= 10
                    if near(delete):
                        self.removed.emit(key)
                        return
                    if near(rotate):
                        mode = "rotate"
                    elif min((point - p).manhattanLength() for p in corners) < min(
                            10, (point - sum(corners, QPointF()) / 4).manhattanLength()):
                        mode = "scale"
                if mode or polygon.containsPoint(scene, Qt.FillRule.OddEvenFill) or (
                    self.overlays[key][0].intersects(self.mapToScene(
                        int(point.x()) - 3, int(point.y()) - 3, 6, 6).boundingRect())
                ):
                    self.selected.emit(key)
                    self.gesture = key, mode or "move", scene
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.gesture:
            self._drag(event)
        else:
            super().mouseMoveEvent(event)

    def _drag(self, event):
        key, mode, last = self.gesture
        now = self.mapToScene(event.position().toPoint())
        if now != last:
            self.manipulated.emit(key, mode, (last.x(), last.y()), (now.x(), now.y()))
            self.gesture = key, mode, now
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.gesture:
            self._drag(event)
            self.gesture = None
        else:
            super().mouseReleaseEvent(event)
