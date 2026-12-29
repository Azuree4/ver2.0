"""Shared image masking and robust geometry primitives."""
import cv2
import numpy as np

MIN_AREA = 2000

HOLE_MIN = 10

LINE_TOL_PX = 1.5

def board_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (60, 90, 50), (95, 255, 255))
    cs, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("Khong tim thay nen xanh trong anh")
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    mask = np.zeros(green.shape, np.uint8)
    cv2.fillPoly(mask, [hull], 255)
    return cv2.erode(mask, np.ones((7, 7), np.uint8))

def channel(img, name="R"):
    if name == "R":
        return img[..., 2].astype(np.float32)
    if name == "gray":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if name == "a":
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    if name == "S":
        return 255 - cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    raise ValueError(f"Kenh mau khong ho tro: {name}")

def fit_circle(p, tol=0.6, iters=400, seed=0):
    rng = np.random.default_rng(seed)

    def lsq(q):
        c0 = q.mean(0)
        d = q - c0
        s = np.linalg.lstsq(np.c_[2 * d, np.ones(len(d))], (d ** 2).sum(1), rcond=None)[0]
        return s[0] + c0[0], s[1] + c0[1], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)

    if len(p) < 3:
        raise ValueError("Khong du diem de fit duong tron")
    best = None
    for _ in range(iters):
        x, y, r = lsq(p[rng.choice(len(p), 3, replace=False)])
        if not np.isfinite(r) or r > 500:
            continue
        ok = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - r) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < 3:
        raise ValueError("Fit duong tron that bai")
    for _ in range(5):
        x, y, r = lsq(p[best])
        e = np.hypot(p[:, 0] - x, p[:, 1] - y) - r
        best = np.abs(e) < tol
    return x, y, r, float(np.sqrt((e[best] ** 2).mean())), float(best.mean())

def _line_from_points(a, b):
    d = b - a
    norm = np.linalg.norm(d)
    if norm < 1e-9:
        return None
    n = np.array([-d[1], d[0]]) / norm
    return n, float(n @ a)

def fit_line_ransac(points, tol=LINE_TOL_PX, iters=500, seed=0):
    """Fit n.x=c using RANSAC, then refine with all inliers by SVD."""
    p = np.asarray(points, np.float64)
    if len(p) < 2:
        raise ValueError("Khong du diem de fit canh")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        ids = rng.choice(len(p), 2, replace=False)
        line = _line_from_points(p[ids[0]], p[ids[1]])
        if line is None:
            continue
        n, c = line
        ok = np.abs(p @ n - c) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    if best is None or best.sum() < 2:
        raise ValueError("RANSAC fit canh that bai")
    q = p[best]
    center = q.mean(0)
    _, _, vh = np.linalg.svd(q - center, full_matrices=False)
    tangent = vh[0]
    normal = np.array([-tangent[1], tangent[0]])
    return normal, float(normal @ center), float(np.sqrt(np.mean((q @ normal - normal @ center) ** 2)))

