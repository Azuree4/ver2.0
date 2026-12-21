"""Demo offline cho báo cáo: xử lý mọi ảnh trong anh/, lưu các bước và CSV.
Chạy: python demo.py
Tách biên, phân lớp, tính tâm và góc 3 loại phôi trên nền xanh.
"""
import csv
import argparse
from pathlib import Path
import cv2
import numpy as np
from pixel_to_machine import pixel_to_machine, machine_to_pixel, K, D

def centroid(p):
    m = cv2.moments(p.astype(np.float32))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def angle(v):
    return np.degrees(np.arctan2(v[1], v[0])) % 360


def draw_frame(canvas, origin, unit_x, length, label, O, height, color_x, color_y):
    """Vẽ hệ trục tọa độ máy (origin đang tính tương đối với O) lên ảnh."""
    unit_x = np.asarray(unit_x, np.float64)
    unit_x /= np.linalg.norm(unit_x)
    unit_y = np.array([-unit_x[1], unit_x[0]])  # +Y ngược chiều kim đồng hồ từ +X

    def pixel(point):
        absolute = (np.asarray(point, np.float64).reshape(1, 2) + O)
        return tuple(np.rint(machine_to_pixel(absolute, height)[0]).astype(int))

    p0 = pixel(origin)
    for direction, color, axis_name in ((unit_x, color_x, "+x"),
                                         (unit_y, color_y, "+y")):
        p1 = pixel(origin + direction * length)
        cv2.arrowedLine(canvas, p0, p1, color, 2, cv2.LINE_AA, tipLength=0.18)
        cv2.putText(canvas, axis_name, (p1[0] + 5, p1[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, axis_name, (p1[0] + 5, p1[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.circle(canvas, p0, 5, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, p0, 3, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, label, (p0[0] + 6, p0[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, (p0[0] + 6, p0[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def xu_ly(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # 1. ROI = tấm nền xanh
    green = cv2.inRange(hsv, (60, 100, 50), (100, 255, 255))
    cs, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plate = cv2.convexHull(max(cs, key=cv2.contourArea))
    roi = np.zeros(green.shape, np.uint8)
    cv2.fillConvexPoly(roi, plate, 255)
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8))

    # 2. Ngưỡng tự thích nghi: Otsu trên kênh a*, chỉ lấy điểm trong ROI
    a = cv2.GaussianBlur(lab[:, :, 1], (3, 3), 0)
    thr, _ = cv2.threshold(a[roi > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((a > thr) & (roi > 0)).astype(np.uint8) * 255

    # 3. Contour phân tầng
    cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)


    # Gốc O = đỉnh vuông của tam giác trắng: giao của cạnh trái và cạnh đáy tấm nền
    pc = max(cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
             key=cv2.contourArea)
    pts = pixel_to_machine(pc.reshape(-1, 2), height=0)
    left = pts[(np.abs(pts[:, 0]) < 8) & (pts[:, 1] > 40) & (pts[:, 1] < 260)]
    bottom = pts[(np.abs(pts[:, 1]) < 8) & (pts[:, 0] > 40) & (pts[:, 0] < 260)]
    kl, bl = np.polyfit(left[:, 1], left[:, 0], 1)    # x = kl*y + bl
    kb, bb = np.polyfit(bottom[:, 0], bottom[:, 1], 1)  # y = kb*x + bb
    ox = (kl * bb + bl) / (1 - kl * kb)
    O = np.array([ox, kb * ox + bb])
    print("O do trong anh (he cu) =", O.round(2),
          " goc nghieng canh day/trai (deg) =",
          np.degrees([np.arctan(kb), -np.arctan(kl)]).round(2))


    def mm(c):
        return pixel_to_machine(c.reshape(-1, 2)) - O

    out = img.copy()
    dot_check = img.copy()
    results = []
    local_frames = []
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or cv2.contourArea(c) < 2000 or len(c) < 50:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if x <= plate[:, 0, 0].min() + 8:  # bỏ tam giác đánh dấu gốc O
            if cv2.contourArea(c) < 4000:
                continue
        holes = sorted((cs[j] for j in range(len(cs))
                        if hier[0][j][3] == i and cv2.contourArea(cs[j]) > 500),
                       key=cv2.contourArea, reverse=True)

        # 4. Lỗ đánh dấu: chấm tối nằm trong phần gỗ
        wood = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(wood, [c], -1, 255, -1)
        cv2.drawContours(wood, holes, -1, 0, -1)
        wood = cv2.erode(wood, np.ones((3, 3), np.uint8))
        dark = ((lab[:, :, 0] < 0.6 * np.median(lab[:, :, 0][wood > 0])) & (wood > 0)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(dark)
        # Bỏ vùng tối sát biên gỗ (thường là cạnh bên/bóng), giữ chấm nằm sâu trong vật liệu.
        edge_dist = cv2.distanceTransform(wood, cv2.DIST_L2, 3)
        dots = []
        for k in range(1, n):
            if not 8 <= st[k, 4] <= 120:
                continue
            px, py = np.rint(cen[k]).astype(int)
            clear = edge_dist[py, px] >= 2.0
            color = (0, 200, 0) if clear else (0, 140, 255)
            cv2.circle(dot_check, (px, py), 7, color, 2)
            cv2.putText(dot_check, f"{st[k, 4]}px", (px + 8, py), 0, 0.45, color, 1)
            if clear:
                dots.append((st[k, 4], cen[k]))
        dot = max(dots, key=lambda d: d[0])[1] if dots else None
        if dot is not None:
            cv2.drawMarker(dot_check, tuple(np.rint(dot).astype(int)), (255, 0, 0),
                           cv2.MARKER_TILTED_CROSS, 14, 2)

        ang = None
        if not holes:
            name, main = "dia tron dac", c
        elif len(holes) == 1:
            name, main = "vanh khuyen", holes[0]
        else:
            name, main = "mo bia", holes[0]
        (cx, cy), axes, _ = cv2.fitEllipse(mm(main).astype(np.float32))
        ctr = np.array([cx, cy])
        if name == "mo bia":          # hướng: tâm vòng -> tâm lỗ quai
            direction = centroid(mm(holes[1])) - ctr
            ang = angle(direction)
            local_frames.append((ctr, direction, "O_mo_bia"))
        elif name == "vanh khuyen" and dot is not None:  # tâm -> lỗ đánh dấu
            direction = mm(dot[None, :])[0] - ctr
            ang = angle(direction)
            local_frames.append((ctr, direction, "O_vanh_khuyen"))

        outer = cv2.minEnclosingCircle(mm(c).astype(np.float32))[1] * 2
        results.append((name, ctr, ang, np.mean(axes), outer))

        cv2.drawContours(out, [c] + holes, -1, (0, 0, 255), 1)
        u = (cv2.moments(main)["m10"] / cv2.moments(main)["m00"],
             cv2.moments(main)["m01"] / cv2.moments(main)["m00"])
        u = tuple(int(round(v)) for v in u)
        cv2.drawMarker(out, u, (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        label = f"{name} ({cx:.1f},{cy:.1f}) " + ("" if ang is None else f"{ang:.1f}deg")
        cv2.putText(out, label, (x + w + 8, y + h // 2), 0, 0.6, (255, 255, 255), 2)

    # Hệ bàn máy có gốc tại O (góc vuông tam giác trắng dưới trái).
    draw_frame(out, np.zeros(2), np.array([1.0, 0.0]), 35, "O_ban",
               O, 0, (0, 255, 255), (255, 180, 0))
    # Hệ cục bộ: +Y luôn vuông góc +X theo chiều ngược kim đồng hồ.
    for origin, direction, label in local_frames:
        draw_frame(out, origin, direction, 14, label, O, 2,
                   (255, 255, 0), (255, 0, 255))
    return results, out, a, mask, thr, dot_check


parser = argparse.ArgumentParser(description="Xu ly anh phoi theo pipeline demo_phoi")
parser.add_argument("--input", type=Path, default=Path("anh"), help="Thu muc anh dau vao")
parser.add_argument("--output", type=Path, default=Path("ket_qua"), help="Thu muc ket qua")
args = parser.parse_args()
root = args.output
rows = []
for path in sorted(args.input.glob("*.[jp][pn]g")):
    img = cv2.imread(str(path))
    results, out, a_chan, mask, thr, dot_check = xu_ly(img)
    d = root / path.stem
    d.mkdir(parents=True, exist_ok=True)
    edges = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(edges, cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, 255, 1)
    for name, image in [("1_anh_goc", img), ("2_khu_meo", cv2.undistort(img, K, D, None, K)),
                        ("3_kenh_a", a_chan), ("4_mat_na_otsu", mask),
                        ("5_bien", edges), ("6_ket_qua", out)]:
        cv2.imwrite(str(d / f"{name}.png"), image)
    cv2.imwrite(str(d / "7_kiem_tra_dau.png"), dot_check)
    for name, ctr, ang, d_fit, d_out in results:
        rows.append([path.name, name, round(ctr[0], 2), round(ctr[1], 2),
                     "" if ang is None else round(ang, 2), round(d_fit, 2), round(d_out, 2), thr])
        print(path.name, rows[-1][1:])

root.mkdir(exist_ok=True)
with open(root / "bang_ket_qua.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["anh", "lop", "X_mm", "Y_mm", "goc_deg", "D_tam_mm", "D_bao_mm", "nguong_a"])
    w.writerows(rows)
