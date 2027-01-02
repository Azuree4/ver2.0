from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import ezdxf
import numpy as np
from ezdxf import units as dxf_units
from PIL import Image
from PySide6.QtWidgets import QApplication
from shapely.geometry import LineString, Polygon, box

from controller.app_controller import AppController
from design.design_model import (
    DesignRepository,
    RasterEngravingDesign,
    VectorEngravingDesign,
)
from design.design_normalizer import (
    DesignNormalizationError,
    normalize_vector_design,
    transform_raster_design,
    transform_vector_design,
)
from design.design_preview import render_design_preview
from design.dxf_loader import DesignLoadError, load_dxf
from design.image_loader import RasterLoadError, load_raster, trace_logo
from design.svg_loader import SvgLoadError, load_svg
from design.text_generator import text_to_design
from ui.main_window import MainWindow


class DesignProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_vector_unit_normalization_and_transform_preserve_aspect_by_default(self):
        design = normalize_vector_design(
            "v-1", "inch-square", box(0, 0, 2, 1), source_units="in"
        )
        self.assertEqual(design.units, "mm")
        self.assertEqual(design.bbox_xyxy_mm, (0.0, 0.0, 50.8, 25.4))

        resized = transform_vector_design(
            design, scale_x=2.0, rotation_deg=90, translation_xy_mm=(10, -5)
        )
        min_x, min_y, max_x, max_y = resized.bbox_xyxy_mm
        self.assertAlmostEqual(max_x - min_x, 50.8)
        self.assertAlmostEqual(max_y - min_y, 101.6)
        self.assertAlmostEqual((min_x + max_x) / 2, 35.4)
        self.assertAlmostEqual((min_y + max_y) / 2, 7.7)
        self.assertEqual(design.bbox_xyxy_mm, (0.0, 0.0, 50.8, 25.4))

    def test_unknown_units_are_not_guessed(self):
        with self.assertRaises(DesignNormalizationError):
            normalize_vector_design("v-1", "unknown", box(0, 0, 10, 10), source_units="unitless")

    def test_white_artwork_on_black_and_black_on_white_preserve_cutout(self):
        pixels = np.zeros((40, 60, 3), np.uint8)
        pixels[4:36, 5:55] = 255
        pixels[12:28, 20:40] = 0
        for data in (pixels, 255 - pixels):
            logo = RasterEngravingDesign("logo", "test", data, (60, 40))
            region = trace_logo(logo).geometry
            self.assertTrue(region.contains(box(14, -1, 17, 1)))
            self.assertTrue(region.disjoint(box(-5, -5, 5, 5)))
            self.assertTrue(region.disjoint(box(27, -1, 29, 1)))

    def test_dxf_loads_supported_entities_and_converts_inches_to_mm(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "supported.dxf"
            doc = ezdxf.new(setup=False)
            doc.units = dxf_units.IN
            msp = doc.modelspace()
            msp.add_line((0, 0), (1, 0))
            msp.add_arc((2, 2), 1, 0, 90)
            msp.add_circle((4, 4), 1)
            msp.add_lwpolyline([(0, 2), (1, 2), (1, 3)], close=True)
            msp.add_polyline2d([(3, 0), (4, 0), (4, 1)], close=True)
            msp.add_spline(fit_points=[(5, 0), (6, 1), (7, 0)])
            doc.saveas(path)

            design = load_dxf(path, curve_tolerance_mm=0.05)
        self.assertEqual(design.kind, "vector")
        self.assertEqual(design.units, "mm")
        self.assertEqual(design.source_units, "in")
        self.assertAlmostEqual(design.geometry.bounds[2], 7 * 25.4, delta=0.2)
        self.assertEqual(design.metadata["entity_count"], 6)

    def test_dxf_requires_declared_or_explicit_units(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unitless.dxf"
            doc = ezdxf.new(setup=False)
            doc.units = 0
            doc.modelspace().add_line((0, 0), (10, 0))
            doc.saveas(path)
            with self.assertRaises(DesignLoadError):
                load_dxf(path)
            explicit = load_dxf(path, units="cm")
        self.assertAlmostEqual(explicit.geometry.length, 100.0)

    def test_svg_path_units_viewbox_and_hole_are_preserved(self):
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="2in" height="1in"
          viewBox="0 0 200 100">
          <path fill-rule="evenodd"
            d="M0 0 H100 V100 H0 Z M25 25 H75 V75 H25 Z"/>
        </svg>"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hole.svg"
            path.write_text(svg, encoding="utf-8")
            design = load_svg(path)
        self.assertIsInstance(design, VectorEngravingDesign)
        self.assertAlmostEqual(design.geometry.area, 7500 * 0.254**2, places=4)
        self.assertAlmostEqual(design.geometry.bounds[2], 25.4, places=4)
        self.assertAlmostEqual(design.geometry.bounds[3], 25.4, places=4)
        self.assertEqual(design.units, "mm")

    def test_svg_curves_and_transform_become_vector_geometry(self):
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm"
          viewBox="0 0 100 50"><g transform="translate(10 0)">
          <path d="M0 10 C0 0 20 0 20 10 A10 5 0 0 1 0 10 Z"/>
          </g></svg>"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "curve.svg"
            path.write_text(svg, encoding="utf-8")
            design = load_svg(path)
        self.assertTrue(design.geometry.is_valid)
        self.assertGreater(design.geometry.area, 0)
        self.assertGreater(design.geometry.bounds[0], 9.9)
        self.assertLessEqual(design.geometry.bounds[2], 30.1)

    def test_svg_without_physical_viewport_fails_clearly(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.svg"
            path.write_text("<svg><path d='M0 0 L10 0'/></svg>", encoding="utf-8")
            with self.assertRaises(SvgLoadError):
                load_svg(path)

    def test_svg_shape_lengths_with_units_are_converted_to_mm(self):
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm"
          viewBox="0 0 100 100"><rect x="10mm" y="20mm" width="30mm" height="40mm"/>
        </svg>"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "units.svg"
            path.write_text(svg, encoding="utf-8")
            design = load_svg(path)
        self.assertEqual(design.geometry.bounds, (10.0, 40.0, 40.0, 80.0))

    def test_raster_import_retains_pixels_and_requires_physical_size_or_dpi(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raster.png"
            pixels = np.zeros((20, 40, 3), dtype=np.uint8)
            pixels[:, :, 0] = 180
            Image.fromarray(pixels, mode="RGB").save(path)
            with self.assertRaises(RasterLoadError):
                load_raster(path)
            design = load_raster(path, physical_size_mm=(80, 40))
        self.assertIsInstance(design, RasterEngravingDesign)
        np.testing.assert_array_equal(design.raster_data, pixels)
        self.assertEqual(design.physical_size_mm, (80.0, 40.0))
        self.assertEqual(design.bbox_xyxy_mm, (-40.0, -20.0, 40.0, 20.0))

    def test_raster_scale_rotate_translate_is_non_destructive(self):
        pixels = np.arange(20 * 40, dtype=np.uint8).reshape(20, 40)
        design = RasterEngravingDesign("r-1", "raster", pixels, (80, 40))
        moved = transform_raster_design(
            design, scale_x=2, rotation_deg=90, translation_xy_mm=(5, 10)
        )
        self.assertEqual(moved.raster_data.shape, pixels.shape)
        np.testing.assert_array_equal(moved.raster_data, pixels)
        min_x, min_y, max_x, max_y = moved.bbox_xyxy_mm
        self.assertAlmostEqual(max_x - min_x, 80)
        self.assertAlmostEqual(max_y - min_y, 160)
        self.assertAlmostEqual((min_x + max_x) / 2, 5)
        self.assertAlmostEqual((min_y + max_y) / 2, 10)

    def test_repository_saves_loads_and_deletes_vector_and_raster_designs(self):
        with tempfile.TemporaryDirectory() as folder:
            repository = DesignRepository(folder)
            vector = VectorEngravingDesign("v-1", "vector", box(1, 2, 3, 4))
            repository.add(vector)
            vector_manifest = repository.save(vector.design_id)
            loaded_vector = repository.load(vector_manifest)
            self.assertTrue(loaded_vector.geometry.equals(vector.geometry))

            source = Path(folder) / "original.png"
            Image.fromarray(np.full((4, 6, 3), 100, dtype=np.uint8)).save(source)
            raster = load_raster(source, physical_size_mm=(12, 8))
            repository.add(raster)
            raster_manifest = repository.save(raster.design_id)
            loaded_raster = repository.load(raster_manifest)
            np.testing.assert_array_equal(loaded_raster.raster_data, raster.raster_data)
            self.assertEqual(loaded_raster.physical_size_mm, (12.0, 8.0))
            repository.delete(raster.design_id)
            self.assertFalse(raster_manifest.exists())
            self.assertFalse((Path(folder) / f"{raster.design_id}.asset.png").exists())

    def test_repository_load_all_restores_saved_designs(self):
        with tempfile.TemporaryDirectory() as folder:
            first = DesignRepository(folder)
            first.add(VectorEngravingDesign("v-2", "persisted", box(0, 0, 2, 1)))
            first.save("v-2")
            restored = DesignRepository(folder).load_all()
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0].design_id, "v-2")

    def test_text_becomes_vector_outlines_in_millimetres(self):
        font_candidates = [
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        font_path = next((path for path in font_candidates if path.is_file()), None)
        if font_path is None:
            self.skipTest("No sample TTF font installed in the test environment.")
        design = text_to_design("A1", font_path=font_path, font_size_mm=10)
        self.assertIsInstance(design, VectorEngravingDesign)
        self.assertTrue(design.geometry.is_valid)
        self.assertGreater(design.geometry.area, 0)
        self.assertEqual(design.units, "mm")
        self.assertEqual(design.metadata["text"], "A1")

    def test_preview_displays_vector_and_raster_without_changing_aspect(self):
        vector = VectorEngravingDesign("v-3", "outline", box(0, 0, 40, 20))
        pixels = np.full((20, 40, 3), 120, dtype=np.uint8)
        raster = RasterEngravingDesign("r-2", "bitmap", pixels, (40, 20))
        preview = render_design_preview([vector, raster], canvas_size=(400, 300))
        self.assertEqual(preview.shape, (300, 400, 3))
        self.assertGreater(cv2.countNonZero(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)), 0)
        self.assertFalse(np.all(preview == 250))

    def test_gui_design_library_previews_and_saves_selected_vector(self):
        with tempfile.TemporaryDirectory() as folder:
            controller = AppController()
            window = MainWindow(controller)
            window.design_repository = DesignRepository(folder)
            window.design_list.clear()
            window._designs_by_id.clear()
            window._register_design(
                VectorEngravingDesign("ui-design", "UI preview", box(0, 0, 12, 6))
            )
            self.assertEqual(window.design_list.count(), 1)
            self.assertFalse(window.design_before_view._item.pixmap().isNull())
            self.assertTrue(window.image_view._item.pixmap().isNull())
            window._save_selected_design()
            self.assertTrue((Path(folder) / "ui-design.design.json").exists())
            controller.shutdown()
            window.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
