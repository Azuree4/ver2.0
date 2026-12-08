from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QFileDialog, QLabel, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit,
    QSplitter, QVBoxLayout, QWidget, QHBoxLayout, QPushButton, QFormLayout, QGroupBox,
    QInputDialog,
)
import numpy as np
from controller.app_controller import AppController
from design.design_model import Design, DesignRepository, VectorEngravingDesign
from design.design_preview import render_design_preview
from design.design_normalizer import transform_raster_design, transform_vector_design
from design.dxf_loader import DesignLoadError, load_dxf
from design.image_loader import RasterLoadError, load_raster
from design.svg_loader import load_svg
from design.text_generator import text_to_design
from ui.image_view import ImageView

class MainWindow(QMainWindow):
    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.current_image_path: str | None = None
        self.workpieces = []
        self._workpieces_by_id = {}
        self.design_repository = DesignRepository(Path(__file__).resolve().parents[1] / "output" / "designs")
        self._designs_by_id: dict[str, Design] = {}
        self._saved_designs = self.design_repository.load_all()
        self._designs_by_id = {design.design_id: design for design in self._saved_designs}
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
        left_layout.addWidget(QLabel("Design Library"))
        self.design_list = QListWidget()
        self.design_list.setAlternatingRowColors(True)
        left_layout.addWidget(self.design_list, 1)
        for design in self._saved_designs:
            from PySide6.QtWidgets import QListWidgetItem

            item = QListWidgetItem(f"{design.name}  [{design.kind}]")
            item.setData(Qt.ItemDataRole.UserRole, design.design_id)
            self.design_list.addItem(item)
        design_buttons = QHBoxLayout()
        self.add_text_button = QPushButton("Add Text")
        self.import_design_button = QPushButton("Import")
        design_buttons.addWidget(self.add_text_button)
        design_buttons.addWidget(self.import_design_button)
        left_layout.addLayout(design_buttons)
        design_actions = QHBoxLayout()
        self.save_design_button = QPushButton("Save")
        self.delete_design_button = QPushButton("Delete")
        design_actions.addWidget(self.save_design_button)
        design_actions.addWidget(self.delete_design_button)
        left_layout.addLayout(design_actions)
        self.transform_design_button = QPushButton("Scale / Rotate / Move")
        left_layout.addWidget(self.transform_design_button)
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
        self.design_list.currentItemChanged.connect(self._select_design)
        self.add_text_button.clicked.connect(self._add_text_design)
        self.import_design_button.clicked.connect(self._import_design)
        self.save_design_button.clicked.connect(self._save_selected_design)
        self.delete_design_button.clicked.connect(self._delete_selected_design)
        self.transform_design_button.clicked.connect(self._transform_selected_design)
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

    def _register_design(self, design: Design) -> None:
        self.design_repository.add(design)
        self._designs_by_id[design.design_id] = design
        from PySide6.QtWidgets import QListWidgetItem

        item = QListWidgetItem(f"{design.name}  [{design.kind}]")
        item.setData(Qt.ItemDataRole.UserRole, design.design_id)
        self.design_list.addItem(item)
        self.design_list.setCurrentItem(item)
        self._append_log(f"Design loaded: {design.name} ({design.kind}).")

    @Slot(object, object)
    def _select_design(self, current, _previous) -> None:
        if current is None:
            return
        design = self._designs_by_id.get(current.data(Qt.ItemDataRole.UserRole))
        if design is None:
            return
        try:
            self.image_view.set_image(render_design_preview(design))
            self.image_label.setText(f"Design: {design.name}")
            self.statusBar().showMessage(
                f"{design.kind.title()} design | bounds mm: {design.bbox_xyxy_mm}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "Design preview failed", str(exc))

    @Slot()
    def _add_text_design(self) -> None:
        text, accepted = QInputDialog.getMultiLineText(self, "Create text design", "Text")
        if not accepted or not text:
            return
        font_path, _ = QFileDialog.getOpenFileName(
            self, "Choose font file", "", "Fonts (*.ttf *.otf)"
        )
        if not font_path:
            return
        size, accepted = QInputDialog.getDouble(
            self, "Text size", "Font size (mm)", 10.0, 0.1, 1000.0, 2
        )
        if not accepted:
            return
        try:
            self._register_design(
                text_to_design(text, font_path=font_path, font_size_mm=size)
            )
        except Exception as exc:
            QMessageBox.warning(self, "Text design failed", str(exc))

    @Slot()
    def _import_design(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import design", "",
            "Design files (*.dxf *.svg *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not path:
            return
        source = Path(path)
        try:
            suffix = source.suffix.lower()
            if suffix == ".dxf":
                try:
                    design = load_dxf(source)
                except DesignLoadError as exc:
                    if "không khai báo đơn vị" not in str(exc):
                        raise
                    unit, accepted = QInputDialog.getItem(
                        self, "DXF units", "Choose the file's declared drawing unit",
                        ["mm", "cm", "in", "ft"], 0, False,
                    )
                    if not accepted:
                        return
                    design = load_dxf(source, units=unit)
            elif suffix == ".svg":
                design = load_svg(source)
            else:
                try:
                    design = load_raster(source)
                except RasterLoadError as exc:
                    if "physical_size_mm" not in str(exc):
                        raise
                    from PIL import Image

                    with Image.open(source) as image:
                        pixel_width, pixel_height = image.size
                    width_text, accepted = QInputDialog.getText(
                        self, "Raster physical width",
                        f"Enter known physical width in mm ({pixel_width} × {pixel_height} px)",
                    )
                    if not accepted:
                        return
                    width_mm = float(width_text)
                    if width_mm <= 0:
                        raise ValueError("Raster width must be greater than zero.")
                    height_mm = width_mm * pixel_height / pixel_width
                    design = load_raster(
                        source, physical_size_mm=(width_mm, height_mm)
                    )
            self._register_design(design)
        except Exception as exc:
            QMessageBox.warning(self, "Design import failed", str(exc))

    @Slot()
    def _transform_selected_design(self) -> None:
        current = self.design_list.currentItem()
        if current is None:
            return
        design_id = current.data(Qt.ItemDataRole.UserRole)
        design = self._designs_by_id[design_id]
        scale_value, accepted = QInputDialog.getDouble(
            self, "Scale design", "Uniform scale factor", 1.0, 0.001, 1000.0, 3
        )
        if not accepted:
            return
        rotation, accepted = QInputDialog.getDouble(
            self, "Rotate design", "Counter-clockwise angle (degrees)", 0.0, -36000, 36000, 2
        )
        if not accepted:
            return
        x_move, accepted = QInputDialog.getDouble(
            self, "Move design", "Translate X (mm)", 0.0, -100000, 100000, 2
        )
        if not accepted:
            return
        y_move, accepted = QInputDialog.getDouble(
            self, "Move design", "Translate Y (mm)", 0.0, -100000, 100000, 2
        )
        if not accepted:
            return
        try:
            transform = (
                transform_vector_design
                if isinstance(design, VectorEngravingDesign)
                else transform_raster_design
            )
            transformed = transform(
                design,
                scale_x=scale_value,
                rotation_deg=rotation,
                translation_xy_mm=(x_move, y_move),
            )
            self._designs_by_id[design_id] = transformed
            self.design_repository.designs[design_id] = transformed
            self._select_design(current, None)
            self._append_log(f"Transformed design: {design.name}")
        except Exception as exc:
            QMessageBox.warning(self, "Design transform failed", str(exc))

    @Slot()
    def _save_selected_design(self) -> None:
        current = self.design_list.currentItem()
        if current is None:
            return
        design_id = current.data(Qt.ItemDataRole.UserRole)
        try:
            path = self.design_repository.save(design_id)
            self._append_log(f"Design saved: {path}")
            self.statusBar().showMessage(f"Saved {path.name}")
        except Exception as exc:
            QMessageBox.warning(self, "Design save failed", str(exc))

    @Slot()
    def _delete_selected_design(self) -> None:
        row = self.design_list.currentRow()
        current = self.design_list.currentItem()
        if current is None:
            return
        design_id = current.data(Qt.ItemDataRole.UserRole)
        design_name = self._designs_by_id[design_id].name
        answer = QMessageBox.question(
            self, "Delete design", f"Delete {design_name} from the design library?"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.design_repository.delete(design_id)
        self._designs_by_id.pop(design_id, None)
        self.design_list.takeItem(row)
        self._append_log(f"Design deleted: {design_name}")
        if self.design_list.count():
            self.design_list.setCurrentRow(min(row, self.design_list.count() - 1))
        else:
            self.image_view.set_image(np.full((480, 640, 3), 250, dtype=np.uint8))
            self.image_label.setText("No design selected")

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

