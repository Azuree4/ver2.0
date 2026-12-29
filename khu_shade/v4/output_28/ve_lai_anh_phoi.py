"""Render the original H9 parallax measurements with the visible table datum."""
import csv
from chay_lai import OUT, ROOT, cv2, np, v4, load_calibration, marker_origin, plate_corners, plate_samples


def render():
    dest = OUT / "H9_anh_phoi_chi_bu_thi_sai"
    with (dest / "ket_qua.csv").open(encoding="utf-8-sig", newline="") as stream:
        measured = {(r["anh"], r["component_id"]): r for r in csv.DictReader(stream)}
    K, D, H, _, C = load_calibration()
    audit = []
    for name in sorted({key[0] for key in measured}):
        image = cv2.imread(str(ROOT.parent / "anh_phoi" / (name + ".jpg")))
        origin = marker_origin(image, plate_corners(plate_samples(image))[3])
        if origin is None:
            raise ValueError(f"Missing white corner on {name}")
        parts, _ = v4.measure(image, K, D, H, C, compensate_parallax=True)
        for record, _ in parts:
            saved = measured[name, str(record["component_id"])]
            for field in ("d_ngoai_mm", "d_trong_mm", "chieu_dai_mm", "chieu_rong_mm"):
                if saved[field]:
                    np.testing.assert_allclose(record[field], float(saved[field]), atol=1e-6, rtol=0)
        canvas = v4.debug_image(image, parts, origin, f"H9 / Cz={C[2]:g} mm / parallax")
        target = dest / (name + "_ketqua.png")
        if not cv2.imwrite(str(target), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(target)
        audit.append(dict(anh=name, O_x_px=origin[0], O_y_px=origin[1], so_phoi=len(parts)))
    assert sum(r["so_phoi"] for r in audit) == len(measured)
    v4.write_csv(dest / "goc_hien_thi.csv", list(audit[0]), audit)
    print(len(audit), len(measured))


if __name__ == "__main__":
    cv2.setNumThreads(2)
    render()
