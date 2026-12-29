from __future__ import annotations
from pathlib import Path
from dataclasses import replace
from design.layout_store import read_layout, save_layout
from design.local_placement import LocalPlacement, fit_annular, frame_fits, is_annular, rotate_xy
from ui.placement_view import PlacementView, painter_path
from ui.text_properties import TextProperties, number
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QFileDialog, QLabel, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit,
    QSplitter, QVBoxLayout, QWidget, QHBoxLayout, QPushButton, QFormLayout, QGroupBox,
    QScrollArea, QGridLayout, QInputDialog, QTabWidget, QComboBox, QDoubleSpinBox, QCheckBox,
)
import numpy as np
import cv2
from controller.app_controller import AppController
from design.design_model import Design, DesignRepository, VectorEngravingDesign
from design.design_preview import render_design_preview
from design.design_normalizer import transform_raster_design, transform_vector_design
from design.dxf_loader import DesignLoadError, load_dxf
from design.image_loader import RasterLoadError, load_raster
from design.svg_loader import load_svg
from design.text_generator import text_to_design
from ui.image_view import ImageView
from ui.machine_workspace import MachineWorkspace
from controller.workflow_service import auto_fit_all, validate_all, load_app_config, prepare_surface, _transformer
from simulation.simulator import LaserSimulator
from vision.vision_adapter import VisionAdapter

class MainWindow(QMainWindow):
    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.current_image_path: str | None = None
        self._library_preview_visible = False
        self.workpieces = []
        self._workpieces_by_id = {}
        self.design_repository = DesignRepository(Path(__file__).resolve().parents[1] / "output" / "designs")
        self._designs_by_id: dict[str, Design] = {}
        self._assignments: dict[str, str] = {}
        self._fit_state = None
        self._validation = {}
        self._simulation = None
        self._placements = {}
        self._edited = set()
        self._instance_text = {}
        self._surfaces = {}
        self._surface_errors = {}
        self._mapper = None
        self._config = load_app_config()
        machine = self._config.get("machine", {})
        self._calibration_enabled = bool(
            self._config.get("calibration", {}).get("enabled", False)
        )
        self._machine_workspace = MachineWorkspace(
            float(machine.get("bed_width_mm", 300.0)),
            float(machine.get("bed_height_mm", 300.0)),
        )
        self._load_layout_on_detect = False
        self._safe_region_visible = True
        self._saved_designs = self.design_repository.load_all()
        self._saved_designs = self._migrate_text_spacing(self._saved_designs)
        self._designs_by_id = {design.design_id: design for design in self._saved_designs}
        self.design_repository.designs.update(self._designs_by_id)
        self.setWindowTitle("Laser Simulator V2")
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
        self.save_layout_button = QPushButton("Save layout")
        self.save_layout_button.clicked.connect(self._save_layout)
        left_layout.addWidget(self.save_layout_button)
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
        self.workspace_tabs = QTabWidget()
        self.image_view = PlacementView()
        self.design_before_view = PlacementView()
        self.machine_view = PlacementView()
        self.simulation_view = ImageView()
        initial_machine_view = self._machine_workspace.render()
        self.machine_view.set_image(initial_machine_view, fit=True)
        self.simulation_view.set_image(initial_machine_view, fit=True)
        self.workspace_tabs.addTab(self.image_view, "Camera / Detection")
        self.workspace_tabs.addTab(self.design_before_view, "Design Before Fit")
        self.workspace_tabs.addTab(self.machine_view, "Machine / After Fit")
        self.workspace_tabs.addTab(self.simulation_view, "Simulation")
        center_layout.addWidget(self.workspace_tabs, 1)
        self.auto_fit_button = QPushButton("Auto Fit All")
        self.validate_button = QPushButton("Validate All")
        self.simulate_button = QPushButton("Simulation")
        self.safe_region_toggle = QCheckBox("Show engraving region")
        self.safe_region_toggle.setChecked(True)
        toolbar.addWidget(self.auto_fit_button)
        toolbar.addWidget(self.validate_button)
        toolbar.addWidget(self.simulate_button)
        toolbar.addWidget(self.safe_region_toggle)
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
        self.property_geometry = QLabel("—")
        self.property_safe_region = QLabel("Chưa hiệu chuẩn")
        self.property_machine_position = QLabel("Chưa hiệu chuẩn")
        self.property_machine_angle = QLabel("—")
        self.property_design_height = QLabel("—")
        self.design_assignment = QComboBox()
        self.fit_strategy = QComboBox()
        self.fit_strategy.addItems(["CENTER_FIT", "MAX_SIZE_FIT", "USER_POSITION_FIT"])
        self.fit_strategy.setCurrentText("MAX_SIZE_FIT")
        self.relative_angle = QDoubleSpinBox()
        self.relative_angle.setRange(-3600, 3600)
        self.relative_angle.setSuffix("°")
        form.addRow("Name", self.property_name)
        form.addRow("Type", self.property_type)
        form.addRow("Center (image px)", self.property_position)
        form.addRow("Angle (legacy deg)", self.property_angle)
        form.addRow("Confidence", self.property_confidence)
        form.addRow("Pose confidence", self.property_pose_confidence)
        form.addRow("Geometry", self.property_geometry)
        form.addRow("Engraving region", self.property_safe_region)
        form.addRow("Machine XY", self.property_machine_position)
        form.addRow("Machine angle", self.property_machine_angle)
        form.addRow("Design", self.design_assignment)
        form.addRow("Design height", self.property_design_height)
        form.addRow("Auto-fit strategy", self.fit_strategy)
        form.addRow("Status", self.property_status)
        right_layout.addWidget(properties)
        self.pose_group = QGroupBox("Placement on workpiece")
        pose_form = QFormLayout(self.pose_group)
        self.pose_fields = {"dx": number(-10000,10000), "dy": number(-10000,10000),
                            "angle": self.relative_angle, "scale": number(.001,1000)}
        for label, widget in zip(("Local X (mm)", "Local Y (mm)", "Rotation", "Scale"), self.pose_fields.values()):
            pose_form.addRow(label, widget)
        grid = QGridLayout()
        for label, row, col in (("Top",0,1), ("Left",1,0), ("Center",1,1), ("Right",1,2), ("Bottom",2,1)):
            button = QPushButton(label)
            button.clicked.connect(lambda _, edge=label: self._align(edge))
            grid.addWidget(button, row, col)
        pose_form.addRow(grid)
        self.bounds_label = QLabel()
        pose_form.addRow(self.bounds_label)
        right_layout.addWidget(self.pose_group)
        self.pose_group.setEnabled(False)
        self.text_properties = TextProperties()
        right_layout.addWidget(self.text_properties)
        right_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        scroll.setMinimumWidth(275)

        columns.addWidget(left)
        columns.addWidget(center)
        columns.addWidget(scroll)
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
        self.fit_button.clicked.connect(self._fit_current_view)
        self.object_list.currentItemChanged.connect(self._select_workpiece)
        self.design_list.currentItemChanged.connect(self._select_design)
        self.add_text_button.clicked.connect(self._add_text_design)
        self.import_design_button.clicked.connect(self._import_design)
        self.save_design_button.clicked.connect(self._save_selected_design)
        self.delete_design_button.clicked.connect(self._delete_selected_design)
        self.transform_design_button.clicked.connect(self._transform_selected_design)
        self.design_assignment.currentIndexChanged.connect(self._assignment_changed)
        for key, widget in self.pose_fields.items():
            widget.valueChanged.connect(lambda value, field=key: self._pose_changed(field, value))
        self.text_properties.changed.connect(self._edit_text)
        self.workspace_tabs.currentChanged.connect(self._camera_preview)
        self.image_view.design_dragged.connect(
            lambda start, end: self._gesture(self.image_view, self.property_name.text(), "move", start, end))

        for view in (self.design_before_view, self.machine_view):
            view.selected.connect(self._canvas_select)
            view.removed.connect(self._detach)
            view.manipulated.connect(lambda key, mode, start, end, canvas=view:
                                     self._gesture(canvas, key, mode, start, end))
        self.auto_fit_button.clicked.connect(self._auto_fit_all)
        self.validate_button.clicked.connect(self._validate_all)
        self.simulate_button.clicked.connect(self._simulate)
        self.safe_region_toggle.toggled.connect(self._set_safe_region_visible)
        self.controller.task_completed.connect(self._task_completed)
        self.controller.task_failed.connect(self._task_failed)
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
        self._library_preview_visible = False
        self.image_view.set_image(image, fit=True)
        self.design_before_view.set_image(image, fit=True)
        self._reset_surfaces()
        self._fit_state = None; self._validation = {}; self._simulation = None
        self.workpieces = []
        self._workpieces_by_id = {}
        self._assignments.clear()
        self._instance_text.clear()
        self._placements.clear()
        self._edited.clear()
        self.object_list.clear()
        self._clear_properties()
        self._load_layout_on_detect = True
        self.current_image_path = path
        self.image_label.setText(Path(path).name)
        self.statusBar().showMessage(f"Image loaded: {width} × {height}")

    @Slot(object)
    def _show_workpieces(self, workpieces: object) -> None:
        self._reset_surfaces()
        if self._library_preview_visible and self.image_view.has_image:
            self.design_before_view.set_image(self.image_view._source_image, fit=True)
            self._library_preview_visible = False
        self.workpieces = list(workpieces)
        classes = {wp.instance_id: wp.class_name for wp in self.workpieces}
        for key in list(self._assignments):
            previous = self._workpieces_by_id.get(key)
            if previous and classes.get(key) != previous.class_name:
                del self._assignments[key]
                self._placements.pop(key, None)
                self._instance_text.pop(key, None)
                self._edited.discard(key)
        for wp in self.workpieces:
            try:
                surface = prepare_surface(wp, _transformer(self._config), self._config)
                if not surface[1].valid:
                    raise ValueError(", ".join(surface[1].errors))
                if self._mapper is None:
                    self._mapper = VisionAdapter()
                self._surfaces[wp.instance_id] = surface
            except Exception as exc:
                self._surface_errors[wp.instance_id] = str(exc)
        self._draw_surfaces()
        self.design_before_view.set_workpieces(self.workpieces)
        if self._load_layout_on_detect and self.workpieces:
            try:
                restored = read_layout(self.design_repository, self.current_image_path, self.workpieces)
                for key, (design_id, pose, text) in restored.items():
                    self._assignments[key] = design_id
                    if key in self._surfaces:
                        machine, safe = self._surfaces[key]
                        source = text or self._designs_by_id[design_id]
                        if is_annular(machine) and isinstance(source, VectorEngravingDesign):
                            if not pose.fits(source.geometry, machine, safe):
                                pose = fit_annular(source.geometry, machine, safe) or pose
                    self._placements[key] = pose
                    self._edited.add(key)
                    if text:
                        self._instance_text[key] = text
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._append_log(f"Could not restore layout: {exc}")
            self._load_layout_on_detect = False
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
        self.design_assignment.blockSignals(True)
        self.design_assignment.clear(); self.design_assignment.addItem("(unassigned)", None)
        for did, design in self._designs_by_id.items(): self.design_assignment.addItem(design.name, did)
        assigned = self._assignments.get(instance_id)
        self.design_assignment.setCurrentIndex(max(0, self.design_assignment.findData(assigned)))
        self.design_assignment.blockSignals(False)
        if workpiece.contour is None:
            self.property_geometry.setText("Contour unavailable")
        else:
            contour = np.asarray(workpiece.contour).reshape(-1, 2)
            x, y, width, height = cv2.boundingRect(contour.astype(np.int32))
            area = abs(cv2.contourArea(contour.astype(np.float32)))
            geometry_text = f"{width}×{height} px; area {area:.0f} px²"
            measurements = workpiece.metadata.get("measurements", {})
            if measurements.get("d_ngoai_mm") is not None:
                geometry_text += f"; D ngoài {measurements['d_ngoai_mm']:.2f} mm"
            if measurements.get("d_trong_mm") is not None:
                geometry_text += f"; D trong {measurements['d_trong_mm']:.2f} mm"
            if measurements.get("chieu_dai_mm") is not None and measurements.get("chieu_rong_mm") is not None:
                geometry_text += f"; {measurements['chieu_dai_mm']:.2f} × {measurements['chieu_rong_mm']:.2f} mm"
            if measurements.get("rms_px") is not None:
                geometry_text += f"; RMS {measurements['rms_px']:.2f} px"
            if workpiece.class_name in {"vanh_khuyen", "mo_bia"}:
                hole_count = workpiece.metadata.get("hole_count_in_mask", 0)
                if not workpiece.metadata.get("hole_boundary_verified", False):
                    geometry_text += "; Chưa xác minh biên lỗ"
                elif workpiece.metadata.get("hole_boundary_source"):
                    geometry_text += "; 1 hole (DXF verified)"
                else:
                    geometry_text += f"; {hole_count} hole(s)"
            self.property_geometry.setText(geometry_text)
        self.property_machine_position.setText("Chưa hiệu chuẩn")
        self.property_machine_angle.setText("—")
        state = self._fit_state
        if workpiece.status == "HOLE_UNVERIFIED":
            status = "Chưa xác minh biên lỗ"
            if not self._calibration_enabled or (state is not None and state.get("blocked")):
                status = "Chưa hiệu chuẩn; " + status
            self.property_safe_region.setText(status)
        elif state is not None and state.get("blocked"):
            self.property_safe_region.setText("Chưa hiệu chuẩn")
        elif state is not None and instance_id in state.get("safe_regions", {}):
            safe_region = state["safe_regions"][instance_id]
            if safe_region.valid:
                self.property_safe_region.setText(
                    f"Sẵn sàng; chừa mép {safe_region.safety_margin_mm:g} mm"
                )
            else:
                self.property_safe_region.setText("; ".join(safe_region.errors))
        elif self._calibration_enabled:
            self.property_safe_region.setText("Chưa tính vùng khắc")
        else:
            self.property_safe_region.setText("Chưa hiệu chuẩn")
        if state is not None and instance_id in state["workpieces"]:
            machine_wp = state["workpieces"][instance_id]
            if machine_wp.origin_xy_mm is not None:
                self.property_machine_position.setText(f"({machine_wp.origin_xy_mm[0]:.2f}, {machine_wp.origin_xy_mm[1]:.2f}) mm")
            if machine_wp.angle_deg is not None: self.property_machine_angle.setText(f"{machine_wp.angle_deg:.2f}°")
        self._refresh_design_preview()
        self.property_type.setText(workpiece.class_name)
        self.property_position.setText(
            "—" if workpiece.center_xy_px is None else
            f"({workpiece.center_xy_px[0]:.1f}, {workpiece.center_xy_px[1]:.1f}) px"
        )
        self.property_angle.setText(
            "—" if workpiece.angle_deg is None else f"{workpiece.angle_deg:.2f}°"
        )
        self.property_confidence.setText(
            "n/a (pipeline không cung cấp)" if workpiece.confidence is None
            else f"{workpiece.confidence:.3f}"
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
            if self.object_list.currentItem() is not None:
                self._set_active_design(design.design_id)
            else:
                self._library_preview_visible = True
                self.design_before_view.set_image(render_design_preview(design))
                self.workspace_tabs.setCurrentWidget(self.design_before_view)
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
        font_name, accepted = QInputDialog.getItem(
            self, "Choose font", "Font family",
            ["Arial", "Times New Roman", "Lexend", "Other font file"], 0, False,
        )
        if not accepted:
            return
        font_candidates = {
            "Arial": [Path("C:/Windows/Fonts/arial.ttf"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts/Arial.ttf"],
            "Times New Roman": [Path("C:/Windows/Fonts/times.ttf"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts/times.ttf"],
            "Lexend": [Path(__file__).resolve().parents[1] / "assets/fonts/Lexend-Regular.ttf",
                       Path.home() / "AppData/Local/Microsoft/Windows/Fonts/Lexend-Regular.ttf"],
        }
        font_path = next((path for path in font_candidates.get(font_name, []) if path.is_file()), None)
        if font_path is None:
            if font_name == "Lexend":
                QMessageBox.information(
                    self, "Lexend font", "Lexend chưa được cài trên máy. Chọn tệp Lexend-Regular.ttf để dùng font này."
                )
            selected_path, _ = QFileDialog.getOpenFileName(
                self, f"Choose {font_name} font file", "", "Fonts (*.ttf *.otf)"
            )
            if not selected_path:
                return
            font_path = Path(selected_path)
        size, accepted = QInputDialog.getDouble(
            self, "Text size", "Font size (mm)", 10.0, 0.1, 1000.0, 2
        )
        if not accepted:
            return
        spacing, accepted = QInputDialog.getDouble(
            self, "Letter spacing", "Space between letters (mm)",
            max(0.8, size * 0.18), 0.0, 100.0, 2,
        )
        if not accepted:
            return
        try:
            self._register_design(
                text_to_design(
                    text, font_path=font_path, font_size_mm=size,
                    letter_spacing_mm=spacing,
                )
            )
        except Exception as exc:
            QMessageBox.warning(self, "Text design failed", str(exc))

    @staticmethod
    def _migrate_text_spacing(designs):
        migrated = []
        for design in designs:
            metadata = getattr(design, "metadata", {})
            full_text = metadata.get("text") if isinstance(metadata, dict) else None
            if (
                isinstance(design, VectorEngravingDesign)
                and isinstance(full_text, str) and len(full_text) > 32
                and design.name == full_text[:32]
            ):
                design = VectorEngravingDesign(
                    design_id=design.design_id, name=full_text,
                    geometry=design.geometry, source_path=design.source_path,
                    source_units=design.source_units, metadata=design.metadata,
                )
                metadata = design.metadata
            if (
                isinstance(design, VectorEngravingDesign)
                and "alignment" not in metadata
                and metadata.get("format") == "text-outline"
                and float(metadata.get("letter_spacing_mm", 0.0)) < max(
                    0.8, float(metadata.get("font_size_mm", 10.0)) * 0.18
                )
                and metadata.get("text") and metadata.get("font_path")
                and Path(metadata["font_path"]).is_file()
            ):
                font_size = float(metadata.get("font_size_mm", 10.0))
                rebuilt = text_to_design(
                    metadata["text"], font_path=metadata["font_path"],
                    font_size_mm=font_size, letter_spacing_mm=max(0.8, font_size * 0.18),
                    name=design.name,
                )
                design = VectorEngravingDesign(
                    design_id=design.design_id, name=design.name,
                    geometry=rebuilt.geometry, source_path=design.source_path,
                    source_units=design.source_units, metadata=rebuilt.metadata,
                )
            migrated.append(design)
        return migrated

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
            self._fit_state = None
            self._validation = {}
            self._simulation = None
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
        for key in list(self._assignments):
            if self._assignments[key] == design_id:
                self._assignments.pop(key)
                self._placements.pop(key, None)
                self._edited.discard(key)
                self._instance_text.pop(key, None)
        self._invalidate()
        self.design_list.takeItem(row)
        if self.object_list.currentItem():
            self._select_workpiece(self.object_list.currentItem(), None)

        self._append_log(f"Design deleted: {design_name}")
        if self.design_list.count():
            self.design_list.setCurrentRow(min(row, self.design_list.count() - 1))
        else:
            if not self.workpieces:
                self.design_before_view.set_image(np.full((480, 640, 3), 250, dtype=np.uint8))
            self.image_label.setText("No design selected")

    def _assignment_changed(self, _index: int) -> None:
        item = self.object_list.currentItem()
        if item is None: return
        wp_id = item.data(Qt.ItemDataRole.UserRole)
        design_id = self.design_assignment.currentData()
        if design_id: self._assignments[wp_id] = design_id
        else: self._assignments.pop(wp_id, None)
        self._placements.pop(wp_id, None)
        self._instance_text.pop(wp_id, None)
        self._edited.discard(wp_id)
        self._invalidate()
        self._refresh_design_preview()

    def _set_active_design(self, design_id):
        index = self.design_assignment.findData(design_id)
        if index < 0:
            self.design_assignment.addItem(self._designs_by_id[design_id].name, design_id)
            index = self.design_assignment.count() - 1
        self.design_assignment.setCurrentIndex(index)
        self.workspace_tabs.setCurrentWidget(self.design_before_view)
        self._refresh_design_preview()

    @staticmethod
    def _geometry_contours(geometry):
        from shapely.geometry import Polygon, LineString, LinearRing
        if geometry.is_empty:
            return []
        if isinstance(geometry, Polygon):
            lines = [(np.asarray(geometry.exterior.coords), True)]
            lines.extend((np.asarray(ring.coords), True) for ring in geometry.interiors)
            return lines
        if isinstance(geometry, (LineString, LinearRing)):
            return [(np.asarray(geometry.coords), isinstance(geometry, LinearRing))]
        if hasattr(geometry, "geoms"):
            return [line for part in geometry.geoms for line in MainWindow._geometry_contours(part)]
        return []

    @property
    def _views(self):
        return self.design_before_view, self.machine_view

    def _invalidate(self):
        self._fit_state = None
        self._validation = {}
        if self._simulation is not None:
            self.simulation_view.set_image(self._machine_workspace.render())
        self._simulation = None

    def _reset_surfaces(self):
        self._invalidate()
        self.image_view.regions.clear()
        self.image_view.viewport().update()
        self._surfaces.clear()
        self._surface_errors.clear()
        for view in self._views:
            view.overlays.clear()
            view.regions.clear()
            view.active = view.gesture = None
            view.viewport().update()
        self.machine_view.set_image(self._machine_workspace.render())

    def _canvas_select(self, key):
        for row in range(self.object_list.count()):
            if self.object_list.item(row).data(Qt.ItemDataRole.UserRole) == key:
                self.object_list.setCurrentRow(row)
                break

    def _detach(self, key):
        self._canvas_select(key)
        self.design_assignment.setCurrentIndex(0)

    def _design(self, key):
        return self._instance_text.get(key) or self._designs_by_id.get(self._assignments.get(key))

    def _project(self, view, points, wp):
        if view is self.machine_view:
            return self._machine_workspace.to_canvas(points)
        thickness = wp.metadata.get("measurements", {}).get("chieu_day_danh_dinh_mm") or 2.
        return self._mapper.machine_to_pixel(points, thickness_mm=thickness)

    def _project_contours(self, view, geometry, wp):
        contours = self._geometry_contours(geometry)
        if not contours:
            return []
        points = self._project(view, np.vstack([p for p, _ in contours]), wp)
        parts = np.split(points, np.cumsum([len(p) for p, _ in contours[:-1]]))
        return [(p, closed) for p, (_, closed) in zip(parts, contours)]

    def _draw_surfaces(self):
        regions = [safe for _, safe in self._surfaces.values()]
        self.machine_view.set_image(self._machine_workspace.render(
            regions, show_safe_regions=self._safe_region_visible))
        view = self.design_before_view
        view.regions.clear()
        if self._safe_region_visible and self._mapper:
            for key, (wp, safe) in self._surfaces.items():
                view.regions[key] = painter_path(self._project_contours(view, safe.safe_region, wp))
        self.image_view.regions = dict(view.regions)
        self.image_view.viewport().update()
        view.viewport().update()

    def _refresh_design_preview(self):
        key = self.property_name.text()
        for view in self._views:
            view.active = key
            for old in list(view.overlays):
                if old not in self._assignments or old not in self._surfaces:
                    del view.overlays[old]
            view.viewport().update()
        design = self._design(key)
        self.text_properties.bind(design)
        editable = key in self._surfaces and isinstance(design, VectorEngravingDesign)
        self.pose_group.setEnabled(editable)
        if not editable:
            if key in self._surface_errors:
                self.property_safe_region.setText(self._surface_errors[key])
            self.bounds_label.setText(self._surface_errors.get(key, ""))
            self.property_design_height.setText("—")
        for instance in self._assignments:
            if instance in self._surfaces and (instance == key or instance not in self.machine_view.overlays):
                self._draw_design(instance)

        self._camera_preview()

    def _camera_preview(self, *_):
        if self.workspace_tabs.currentWidget() is not self.image_view:
            return
        key = self.property_name.text()
        design = self._design(key)
        if key in self._surfaces and key in self._placements and isinstance(design, VectorEngravingDesign):
            wp, _ = self._surfaces[key]
            geometry, _ = self._placements[key].project(design.geometry, wp)
            self.image_view.set_design_preview(self._project_contours(self.image_view, geometry, wp),
                                               draggable=wp.class_name == "hinh_chu_nhat")
        else:
            self.image_view.set_design_preview([])

    def _draw_design(self, key):
        wp, safe = self._surfaces[key]
        design = self._design(key)
        if not isinstance(design, VectorEngravingDesign):
            for view in self._views:
                view.overlays.pop(key, None)
                view.viewport().update()
            return
        if key not in self._placements:
            pose = LocalPlacement()
            if is_annular(wp):
                pose = fit_annular(design.geometry, wp, safe) or LocalPlacement()
            self._placements[key] = pose
        pose = self._placements[key]
        geometry, corners = pose.project(design.geometry, wp)
        valid = frame_fits(corners, safe)
        for view in self._views:
            view.set_overlay(key, self._project_contours(view, geometry, wp),
                             self._project(view, corners, wp), valid)
        if key == self.property_name.text():
            self.property_machine_position.setText(f"({wp.origin_xy_mm[0]:.2f}, {wp.origin_xy_mm[1]:.2f}) mm")
            self.property_machine_angle.setText(f"{wp.angle_deg:.2f}°")
            self.property_safe_region.setText(f"Margin {safe.safety_margin_mm:g} mm")
            self.bounds_label.setText("Inside engraving region" if valid else "Out of Bounds")
            self.bounds_label.setStyleSheet("color: #218759" if valid else "color: #e43142")
            for field, widget in self.pose_fields.items():
                widget.blockSignals(True)
                widget.setValue(getattr(pose, field))
                widget.blockSignals(False)
            height = design.geometry.bounds[3] - design.geometry.bounds[1]
            self.property_design_height.setText(f"{height * pose.scale:.2f} mm")

    def _save_layout(self):
        if not self.current_image_path or not self.workpieces:
            self.statusBar().showMessage("Open an image and detect workpieces first", 4000)
            return
        try:
            path = save_layout(self.design_repository, self.current_image_path, self.workpieces,
                               self._assignments, self._placements, self._instance_text)
            self._append_log(f"Layout saved: {path}")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save layout", str(exc))

    def _set_pose(self, key, pose):
        self._placements[key] = pose
        self._edited.add(key)
        self._invalidate()
        self._draw_design(key)
        self._camera_preview()

    def _pose_changed(self, field, value):
        key = self.property_name.text()
        if key in self._placements:
            self._set_pose(key, replace(self._placements[key], **{field: value}))

    def _gesture(self, canvas, key, mode, start, end):
        wp, _ = self._surfaces[key]
        pose = self._placements[key]
        points = np.array([start, end])
        if canvas is self.machine_view:
            points = self._machine_workspace.from_canvas(points)
        else:
            thickness = wp.metadata.get("measurements", {}).get("chieu_day_danh_dinh_mm") or 2.
            points = self._mapper.pixel_to_machine(points, thickness_mm=thickness)
        if mode == "move":
            dx, dy = rotate_xy(points[1] - points[0], -wp.angle_deg)
            pose = replace(pose, dx=pose.dx + dx, dy=pose.dy + dy)
        else:
            a, b = points - pose.world_center(wp)
            if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-6:
                return
            if mode == "scale":
                pose = replace(pose, scale=np.clip(pose.scale * np.linalg.norm(b) / np.linalg.norm(a), .001, 1000))
            else:
                delta = np.degrees(np.arctan2(a[0]*b[1]-a[1]*b[0], a @ b))
                pose = replace(pose, angle=(pose.angle + delta + 180) % 360 - 180)
        self._set_pose(key, pose)

    def _align(self, edge):
        key = self.property_name.text()
        wp, safe = self._surfaces[key]
        pose = self._placements[key]
        if is_annular(wp):
            aligned = fit_annular(self._design(key).geometry, wp, safe, edge,
                                   None if edge == "Center" else pose.scale)
        elif edge == "Center":
            self._set_pose(key, replace(pose, dx=0, dy=0))
            return
        else:
            from design.local_placement import align_to_region
            aligned = align_to_region(pose, self._design(key).geometry, wp, safe, edge)
        if aligned is not None:
            self._set_pose(key, aligned)
        else:
            self.statusBar().showMessage("No safe alignment at this scale", 4000)

    def _edit_text(self, options):
        key = self.property_name.text()
        original = self._design(key)
        if not original:
            return
        try:
            design = text_to_design(**options, name=original.name)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 4000)
            return
        if key in self._surfaces and is_annular(self._surfaces[key][0]):
            wp, safe = self._surfaces[key]
            pose = self._placements[key]
            if not pose.fits(design.geometry, wp, safe):
                self._placements[key] = fit_annular(design.geometry, wp, safe) or pose
        self._instance_text[key] = design
        self._edited.add(key)
        self._invalidate()
        if key in self._surfaces:
            self._draw_design(key)
    def _fit_current_view(self) -> None:
        view = self.workspace_tabs.currentWidget()
        if isinstance(view, ImageView):
            view.fit_image()

    def _set_safe_region_visible(self, visible: bool) -> None:
        self._safe_region_visible = visible
        self.image_view.set_geometry_visible(visible)
        self._draw_surfaces()

    def _refresh_machine_views(self):
        self._draw_surfaces()
        self._refresh_design_preview()

    def _auto_fit_all(self) -> None:
        if not self.workpieces:
            self._append_log("Auto Fit All: chưa có phôi.")
            return
        workpieces = [wp for wp in self.workpieces if self._assignments.get(wp.instance_id)]
        if not workpieces:
            self._append_log("Auto Fit All: chưa có thiết kế được gán; bỏ qua các phôi.")
            for wp in self.workpieces:
                if wp.instance_id == self.property_name.text():
                    self.property_status.setText("Chưa gán thiết kế")
            return
        assignments = dict(self._assignments)
        designs = dict(self._designs_by_id)
        from jobs.fit_engine import UserSettings
        settings = {}
        for wp in workpieces:
            key = wp.instance_id
            center = (self._placements[key].world_center(self._surfaces[key][0])
                      if key in self._placements and key in self._surfaces else None)
            settings[key] = UserSettings(strategy=self.fit_strategy.currentText(),
                                         user_position_xy_mm=center)
        for key, design in self._instance_text.items():
            designs[design.design_id] = design
            assignments[key] = design.design_id
        placements = {key: self._placements[key] for key in self._edited if key in self._placements}
        self.controller.run_task("auto_fit", lambda: auto_fit_all(workpieces, assignments, designs, settings, placements))

    def _validate_all(self) -> None:
        if self._fit_state is None: self._append_log("Validate All: chưa có kết quả Auto-Fit."); return
        state=self._fit_state; workpieces=list(self.workpieces)
        self.controller.run_task("validate", lambda: validate_all(state, workpieces))

    def _simulate(self) -> None:
        if self._fit_state is None: self._append_log("Simulation: chạy Auto Fit All trước."); return
        if self._fit_state.get("blocked"):
            self._append_log("Simulation: chưa có kết quả Auto Fit hợp lệ do thiếu calibration.")
            return
        state=self._fit_state
        def build():
            cfg=state["config"]; machine=cfg["machine"]
            simulation = LaserSimulator(machine["bed_width_mm"], machine["bed_height_mm"]).simulate(state["jobs"], state["fits"], state["safe_regions"])
            simulation.errors.update(state["failures"])
            simulation.valid = simulation.valid and not state["failures"]
            return simulation
        self.controller.run_task("simulation", build)

    @Slot(str, object)
    def _task_completed(self, task_id: str, result: object) -> None:
        if task_id == "auto_fit":
            self._fit_state=result
            if result.get("blocked"):
                for wp_id, errors in result["failures"].items():
                    message = "; ".join(errors)
                    self._append_log(f"{wp_id}: Auto Fit chưa thực hiện: {message}")
                    if wp_id == self.property_name.text():
                        self.property_status.setText(message)
                        workpiece = self._workpieces_by_id.get(wp_id)
                        if workpiece is not None and workpiece.status == "HOLE_UNVERIFIED":
                            self.property_safe_region.setText(
                                "Chưa hiệu chuẩn; Chưa xác minh biên lỗ"
                            )
                        else:
                            self.property_safe_region.setText("Chưa hiệu chuẩn")
                return
            if self.object_list.currentItem() is not None: self._select_workpiece(self.object_list.currentItem(), None)
            for wp_id, failure in result["failures"].items(): self._append_log(f"{wp_id}: Auto-Fit failed: {'; '.join(failure)}")
            fits=list(result["fits"].values())
            for job in result["jobs"]:
                fit=result["fits"][job.job_id]
                if fit.success: self._append_log(f"{job.workpiece.instance_id}: fitted scale={fit.scale:.4g}, angle={fit.angle_deg:.2f}°")
            for fit in fits:
                if fit.success and "local_placement" in fit.metadata:
                    self._placements[fit.workpiece_id] = fit.metadata["local_placement"]
                    self._draw_design(fit.workpiece_id)
            self._refresh_machine_views()
            self.workspace_tabs.setCurrentWidget(self.machine_view)
            self._append_log(f"Auto Fit All complete: {sum(f.success for f in fits)}/{len(fits)} valid; calibration enabled.")
        elif task_id == "validate":
            self._validation=result
            for row in range(self.object_list.count()):
                item_widget = self.object_list.item(row); wp_id = item_widget.data(Qt.ItemDataRole.UserRole)
                validation = result.get(wp_id)
                if validation is not None:
                    wp = self._workpieces_by_id[wp_id]
                    confidence = "n/a" if wp.confidence is None else f"{wp.confidence:.3f}"
                    item_widget.setText(f"{wp.instance_id}  {wp.class_name}  conf={confidence}  [{ 'VALID' if validation['valid'] else 'INVALID' }]")
            for wp_id, item in result.items(): self._append_log(f"{wp_id}: {'VALID' if item['valid'] else 'INVALID'}" + (" — " + "; ".join(item['errors']) if item['errors'] else ""))
        elif task_id == "simulation":
            self._simulation=result
            self.simulation_view.set_image(self._machine_workspace.render(
                self._fit_state["safe_regions"].values(),
                self._fit_state["fits"].values(), result,
                show_safe_regions=self._safe_region_visible,
            ))
            self.workspace_tabs.setCurrentWidget(self.simulation_view)
            for wp_id, errs in result.errors.items(): self._append_log(f"{wp_id}: Simulation invalid: {'; '.join(errs)}")
            for n, wp_id in enumerate(result.workpiece_order, 1): self._append_log(f"Simulation order {n}: {wp_id}")
            self._append_log(f"Simulation {'VALID' if result.valid else 'INVALID'}; {len(result.steps)} motion steps (laser ON only on engrave vectors).")

    @Slot(str, str)
    def _task_failed(self, task_id: str, reason: str) -> None:
        self._append_log(f"{task_id} failed: {reason}")
        self.statusBar().showMessage(f"{task_id} failed: {reason}", 10000)
        if task_id == "auto_fit":
            for wp_id in self._assignments:
                self._append_log(f"{wp_id}: Auto Fit chưa thực hiện: {reason}")
            self.property_status.setText(reason)

    def _clear_properties(self) -> None:
        self.pose_group.setEnabled(False)
        self.bounds_label.clear()
        self.text_properties.bind(None)
        self.property_name.setText("—")
        self.property_type.setText("—")
        self.property_position.setText("—")
        self.property_angle.setText("—")
        self.property_confidence.setText("—")
        self.property_pose_confidence.setText("—")
        self.property_design_height.setText("—")
        self.image_view.set_design_preview([])
        self.property_status.setText("—")
        self.property_safe_region.setText(
            "Chưa hiệu chuẩn" if not self._calibration_enabled else "—"
        )

    @Slot(str, str)
    def _show_image_error(self, path: str, reason: str) -> None:
        QMessageBox.warning(self, "Could not open image", reason)

    @Slot(str)
    def _append_log(self, message: str) -> None:
        self.processing_log.appendPlainText(message)

    @Slot(bool)
    def _set_busy(self, busy: bool) -> None:
        self.centralWidget().setEnabled(not busy)
        self.open_button.setEnabled(not busy)
        self.detect_button.setEnabled(not busy)
        self.auto_fit_button.setEnabled(not busy)
        self.validate_button.setEnabled(not busy)
        self.simulate_button.setEnabled(not busy)
        self.statusBar().showMessage("Loading image…" if busy else "Ready")

    def closeEvent(self, event) -> None:
        self.controller.shutdown()
        super().closeEvent(event)
