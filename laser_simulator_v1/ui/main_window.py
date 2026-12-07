from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QFileDialog, QLabel, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit,
    QSplitter, QVBoxLayout, QWidget, QHBoxLayout, QPushButton, QFormLayout, QGroupBox,
)
from controller.app_controller import AppController
from ui.image_view import ImageView

class MainWindow(QMainWindow):
    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.current_image_path: str | None = None
        self.workpieces = []
        self._workpieces_by_id = {}
        self.setWindowTitle("Laser Simulator V1")
        self.resize(1440, 900)
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        columns = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Object List"))
        self.object_list = QListWidget()
        self.object_list.setAlternatingRowColors(True)
        left_layout.addWidget(self.object_list)
        left.setMinimumWidth(180)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Workspace"))
        self.open_button = QPushButton("Open Image")
        self.detect_button = QPushButton("Detect Workpieces")
        self.fit_button = QPushButton("Fit View")
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.detect_button)
        toolbar.addWidget(self.fit_button)
        toolbar.addStretch(1)
        self.image_label = QLabel("Mở ảnh để bắt đầu")
        toolbar.addWidget(self.image_label)
        center_layout.addLayout(toolbar)
        self.image_view = ImageView()
        center_layout.addWidget(self.image_view, 1)
        center.setMinimumWidth(420)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Properties Panel"))
        properties = QGroupBox("Selection")
        form = QFormLayout(properties)
        self.property_name = QLabel("—")
        self.property_type = QLabel("—")
        self.property_position = QLabel("—")
        self.property_angle = QLabel("—")
        self.property_confidence = QLabel("—")
        self.property_pose_confidence = QLabel("—")
        self.property_status = QLabel("—")
        form.addRow("Name", self.property_name)
        form.addRow("Type", self.property_type)
        form.addRow("Center (image px)", self.property_position)
        form.addRow("Angle (legacy deg)", self.property_angle)
        form.addRow("Confidence", self.property_confidence)
        form.addRow("Pose confidence", self.property_pose_confidence)
        form.addRow("Status", self.property_status)
        right_layout.addWidget(properties)
        right_layout.addStretch(1)
        right.setMinimumWidth(220)

        columns.addWidget(left)
        columns.addWidget(center)
        columns.addWidget(right)
        columns.setStretchFactor(0, 1)
        columns.setStretchFactor(1, 4)
        columns.setStretchFactor(2, 1)
        root_layout.addWidget(columns, 1)

        log_group = QGroupBox("Processing Log")
        log_layout = QVBoxLayout(log_group)
        self.processing_log = QPlainTextEdit()
        self.processing_log.setReadOnly(True)
        self.processing_log.setMaximumBlockCount(1000)
        self.processing_log.setPlaceholderText("Thông báo xử lý sẽ hiển thị tại đây.")
        log_layout.addWidget(self.processing_log)
        root_layout.addWidget(log_group)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Ready")

    def _connect_signals(self) -> None:
        self.open_button.clicked.connect(self._choose_image)
        self.detect_button.clicked.connect(self.controller.detect_workpieces)
        self.fit_button.clicked.connect(self.image_view.fit_image)
        self.object_list.currentItemChanged.connect(self._select_workpiece)
        self.controller.image_loaded.connect(self._show_image)
        self.controller.workpieces_ready.connect(self._show_workpieces)
        self.controller.image_load_failed.connect(self._show_image_error)
        self.controller.log_message.connect(self._append_log)
        self.controller.busy_changed.connect(self._set_busy)

    @Slot()
    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
        )
        if path:
            self.controller.open_image(path)

    @Slot(object, str, int, int)
    def _show_image(self, image: object, path: str, width: int, height: int) -> None:
        self.image_view.set_image(image)
        self.workpieces = []
        self._workpieces_by_id = {}
        self.object_list.clear()
        self._clear_properties()
        self.current_image_path = path
        self.image_label.setText(Path(path).name)
        self.statusBar().showMessage(f"Image loaded: {width} × {height}")

    @Slot(object)
    def _show_workpieces(self, workpieces: object) -> None:
        self.workpieces = list(workpieces)
        self._workpieces_by_id = {wp.instance_id: wp for wp in self.workpieces}
        self.object_list.clear()
        for workpiece in self.workpieces:
            confidence = "n/a" if workpiece.confidence is None else f"{workpiece.confidence:.3f}"
            self.object_list.addItem(
                f"{workpiece.instance_id}  {workpiece.class_name}  "
                f"conf={confidence}  [{workpiece.status}]"
            )
            self.object_list.item(self.object_list.count() - 1).setData(
                Qt.ItemDataRole.UserRole, workpiece.instance_id
            )
        if self.workpieces:
            self.object_list.setCurrentRow(0)
        else:
            self._clear_properties()
            self.image_view.set_workpieces([])

    @Slot(object, object)
    def _select_workpiece(self, current, _previous) -> None:
        if current is None:
            self._clear_properties()
            self.image_view.set_workpieces(self.workpieces)
            return
        instance_id = current.data(Qt.ItemDataRole.UserRole)
        workpiece = self._workpieces_by_id.get(instance_id)
        if workpiece is None:
            return
        self.property_name.setText(workpiece.instance_id)
        self.property_type.setText(workpiece.class_name)
        self.property_position.setText(
            "—" if workpiece.center_xy_px is None else
            f"({workpiece.center_xy_px[0]:.1f}, {workpiece.center_xy_px[1]:.1f}) px"
        )
        self.property_angle.setText(
            "—" if workpiece.angle_deg is None else f"{workpiece.angle_deg:.2f}°"
        )
        self.property_confidence.setText(
            "—" if workpiece.confidence is None else f"{workpiece.confidence:.3f}"
        )
        self.property_pose_confidence.setText(
            "n/a (pipeline không cung cấp)" if workpiece.pose_confidence is None
            else f"{workpiece.pose_confidence:.3f}"
        )
        self.property_status.setText(
            workpiece.status if not workpiece.error else f"{workpiece.status}: {workpiece.error}"
        )
        self.image_view.set_workpieces(self.workpieces, selected_id=instance_id)

    def _clear_properties(self) -> None:
        self.property_name.setText("—")
        self.property_type.setText("—")
        self.property_position.setText("—")
        self.property_angle.setText("—")
        self.property_confidence.setText("—")
        self.property_pose_confidence.setText("—")
        self.property_status.setText("—")

    @Slot(str, str)
    def _show_image_error(self, path: str, reason: str) -> None:
        QMessageBox.warning(self, "Could not open image", reason)

    @Slot(str)
    def _append_log(self, message: str) -> None:
        self.processing_log.appendPlainText(message)

    @Slot(bool)
    def _set_busy(self, busy: bool) -> None:
        self.open_button.setEnabled(not busy)
        self.detect_button.setEnabled(not busy)
        self.statusBar().showMessage("Loading image…" if busy else "Ready")

    def closeEvent(self, event) -> None:
        self.controller.shutdown()
        super().closeEvent(event)

