"""Regression on the 29/12 images. Counts were checked visually, not read by the detector."""
import unittest
from collections import Counter

import numpy as np

from do_bien_dang_v5 import (BG_H, DATA, PART, SHADOW, Background, calibration,
                             measure, read_image)


def expected(name):
    # HCN, MB, VK, including the two intentionally shadowed scenes.
    if name.startswith("bg"):
        return (0, 0, 0)
    if name.startswith("MIX"):
        counts = [(1, 1, 1)]*3 + [(2, 3, 2)] + [(2, 2, 1)]*3 + [(2, 3, 2)]
        return counts[int(name.split("_")[1])-1]
    if name.startswith("shadow"):
        return (2, 2, 2) if name == "shadow_1" else (2, 3, 2)
    count = 2 if "MULTI" in name else 1
    if name in ("MB_MULTI_3", "MB_MULTI_4"):
        count = 3
    return tuple(count if name.startswith(prefix) else 0 for prefix in ("REC", "MB", "RNG"))


class TestMeasurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g0 = calibration(BG_H)
        cls.g = calibration()
        cls.bg = Background.build(sorted(DATA.glob("bg*.jpg")), cls.g0)

    def test_dataset(self):
        names = sorted(DATA.glob("*.jpg"))
        self.assertEqual(len(names), 45)
        np.testing.assert_allclose(self.bg.size, [299.41, 299.70], atol=.15)
        for path in names:
            with self.subTest(image=path.name):
                geom = self.g0 if path.stem.startswith("bg") else self.g
                parts, mask, _, _, info = measure(read_image(path), self.bg, geom)
                counts = Counter(r["loai"] for r, _ in parts)
                target = expected(path.stem)
                self.assertEqual(info["rejected"], 0)
                self.assertEqual(tuple(counts[k] for k in ("chu_nhat", "mo_bia", "vanh_khuyen")), target)
                self.assertEqual(info["uoc_luong"], path.stem.startswith("shadow"))
                self.assertEqual(bool(np.any(mask == PART)), bool(parts))
                if info["uoc_luong"]:
                    self.assertGreater(np.count_nonzero(mask == SHADOW), 30000)
                for r, curves in parts:
                    self.assertLess(r["rms_mm"], .15)
                    cx, cy = np.rint([r["tam_x_px"], r["tam_y_px"]]).astype(int)
                    self.assertEqual(mask[cy, cx] == PART, r["loai"] == "chu_nhat")
                    if r["loai"] == "mo_bia":
                        self.assertGreaterEqual(len(curves), 3)
                        self.assertGreater(r["dai_toan_bo_mm"], r["d_ngoai_mm"])

    def test_illumination(self):
        # Same geometry, smooth synthetic darkening in a 29 px sigma band.
        errors = []
        for name in ("MIX_1", "MIX_4", "MIX_8", "RNG_P13"):
            img = read_image(DATA/(name+".jpg"))
            original = measure(img, self.bg, self.g)[0]
            x = np.arange(img.shape[1])
            d = np.min([abs(x-r["tam_x_px"]) for r, _ in original], axis=0)
            for minimum in (.55, .40):
                factor = 1 - (1-minimum)*np.exp(-.5*(d/29)**2)
                shaded = (img * factor[None, :, None]).astype('uint8')
                trial = measure(shaded, self.bg, self.g)[0]
                self.assertEqual(len(original), len(trial))
                for r, _ in original:
                    matches = [s for s, _ in trial if s["loai"] == r["loai"] and
                               np.hypot(s["tam_x_px"]-r["tam_x_px"], s["tam_y_px"]-r["tam_y_px"]) < 2]
                    self.assertEqual(len(matches), 1)
                    for k in ["chieu_dai_mm", "chieu_rong_mm", "d_ngoai_mm", "d_trong_mm"]:
                        if r[k] is not None:
                            errors.append(abs(r[k]-matches[0][k]))
        print(f"Light perturbation, {len(errors)} dimensions, max delta {max(errors):.4f} mm")
        self.assertLess(max(errors), .1)

    def test_invalid_frame(self):
        for shape in [(100, 100, 3), (1080, 1920, 3)]:
            with self.assertRaises(ValueError):
                measure(np.zeros(shape, dtype="uint8"), self.bg, self.g)


if __name__ == "__main__":
    unittest.main()
