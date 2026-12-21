"""Do bien dang + tam chi tiet go tren nen xanh, bo qua bong va canh ben chay den.
Dung:  python3 do_bien_dang.py anh1.png [anh2.png ...]
Can:   pip install opencv-python numpy scikit-image
"""
import sys, csv, os
import cv2, numpy as np
from skimage.measure import find_contours

MIN_AREA = 2000      # px^2, dien tich nho nhat cua mot chi tiet
HOLE_MIN = 10        # px^2, lo nho nhat duoc giu (lo dinh vi ~ 30 px^2)

def board_mask(img):
    """Vung tam nen xanh (bao loi, co vao 3 px) de loai khung nhom, san gach."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (60, 90, 50), (95, 255, 255))
    cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [hull], 255)
    # goc trang duoi-trai: vung khong xanh dinh vao mep se bi loai o buoc cham bien
    return cv2.erode(m, np.ones((7, 7), np.uint8))

def channel(img, name="R"):
    if name == "R":    return img[..., 2].astype(np.float32)
    if name == "gray": return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if name == "a":    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    if name == "S":    return 255 - cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)

def fit_circle(p, tol=0.6, iters=400, seed=0):
    """RANSAC + binh phuong toi thieu. Chiu duoc phan tay cam khong thuoc duong tron."""
    rng = np.random.default_rng(seed)
    def lsq(q):
        c0 = q.mean(0); d = q - c0
        s = np.linalg.lstsq(np.c_[2*d, np.ones(len(d))], (d**2).sum(1), rcond=None)[0]
        return s[0]+c0[0], s[1]+c0[1], np.sqrt(s[2]+s[0]**2+s[1]**2)
    best = None
    for _ in range(iters):
        x, y, r = lsq(p[rng.choice(len(p), 3, replace=False)])
        if not np.isfinite(r) or r > 500: continue
        ok = np.abs(np.hypot(p[:,0]-x, p[:,1]-y) - r) < tol
        if best is None or ok.sum() > best.sum(): best = ok
    for _ in range(5):
        x, y, r = lsq(p[best])
        e = np.hypot(p[:,0]-x, p[:,1]-y) - r
        best = np.abs(e) < tol
    return x, y, r, float(np.sqrt((e[best]**2).mean())), float(best.mean())

def measure(img, ch="R"):
    C = channel(img, ch); bm = board_mask(img)
    v = C[bm > 0].astype(np.uint8).reshape(-1, 1)
    T0, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((C > T0) & (bm > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    border = (bm > 0) & (cv2.erode(bm, np.ones((3, 3), np.uint8)) == 0)
    parts = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < MIN_AREA or (border & (lab == i)).any(): continue
        pad = 6; y0, x0 = y-pad, x-pad
        sub = C[y0:y+h+pad, x0:x+w+pad]; own = lab[y0:y+h+pad, x0:x+w+pad] == i
        # nguong cuc bo = giua muc go va muc nen quanh CHINH chi tiet nay
        near = cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        far  = cv2.dilate(own.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        wood = np.median(sub[cv2.erode(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0])
        T = (wood + np.median(sub[near & far])) / 2
        # xoa cac chi tiet khac neu lot vao khung cat
        s2 = np.where(near, sub, sub.min())
        cs = []
        for c in find_contours(s2, T):              # duong dong muc duoi pixel
            p = c[:, ::-1] + [x0, y0]
            q = p - p[0]
            A = 0.5*abs(np.dot(q[:,0], np.roll(q[:,1],-1)) - np.dot(q[:,1], np.roll(q[:,0],-1)))
            if A >= HOLE_MIN: cs.append((A, p))
        cs.sort(key=lambda t: -t[0])
        outer, holes = cs[0][1], cs[1:]
        big = [p for A, p in holes if A > MIN_AREA]
        small = [p for A, p in holes if A < 150]
        fo = fit_circle(outer)
        fi = fit_circle(big[0]) if big else None
        kind = "dia" if not big else ("vong" if fo[4] > .9 else "vong+tay")
        ctr = fi if kind == "vong+tay" else fo      # vong lo trong la duong tron day du
        ang = None
        if small:
            m = small[0].mean(0)
            ang = float(np.degrees(np.arctan2(-(m[1]-ctr[1]), m[0]-ctr[0])))
        parts.append(dict(loai=kind, x=ctr[0], y=ctr[1], r_ngoai=fo[2], r_trong=fi[2] if fi else None,
                          rms=ctr[3], goc=ang, T=T, fo=fo, fi=fi, contours=[p for _, p in cs]))
    return sorted(parts, key=lambda d: (d["y"], d["x"])), T0

def draw(img, parts, out, s=2):
    o = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    f = lambda p: np.round(((np.asarray(p)+.5)*s-.5)*16).astype(np.int32)
    for d in parts:
        for c in d["contours"]: cv2.polylines(o, [f(c).reshape(-1,1,2)], True, (0,0,255), 1, cv2.LINE_AA, 4)
        c = tuple(int(v) for v in f([d["x"], d["y"]])//16)
        cv2.drawMarker(o, c, (255,0,0), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(o, f"({d['x']:.2f}, {d['y']:.2f})", (c[0]-85, c[1]+38), 0, .6, (0,0,0), 2, cv2.LINE_AA)
    cv2.imwrite(out, o)

if __name__ == "__main__":
    rows = []
    for f in sys.argv[1:]:
        img = cv2.imread(f); ps, T0 = measure(img)
        stem = os.path.splitext(os.path.basename(f))[0]
        print(f"\n{f}: nguong Otsu kenh R = {T0:.0f}")
        for d in ps:
            r = [stem, d["loai"]] + [None if d[k] is None else round(d[k], 3) for k in ("x","y","r_ngoai","r_trong","rms","goc","T")]
            rows.append(r); print(r[1:])
        draw(img, ps, stem + "_ketqua.png")
    with open("ket_qua.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["anh","loai","x_px","y_px","r_ngoai_px","r_trong_px","rms_px","goc_do","nguong"]); w.writerows(rows)
