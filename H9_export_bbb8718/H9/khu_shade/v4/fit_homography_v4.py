"""Calibrate the 9x9 plate at Z=0, registering table axes on this exposure."""
import cv2
import numpy as np

from geometry_v4 import (KD, ROOT, plane_to_pixels, plate_corners, plate_samples,
                         read_json, save_json, undistort, warp)


def stats(errors):
    return dict(rms=float(np.sqrt(np.mean(errors**2))), max=float(errors.max()))


def main():
    cam = read_json(KD)
    K, D = np.array(cam["camera_matrix"]), np.array(cam["distortion_coefficients"])
    image = cv2.imread(str(ROOT / "charuco9x9.jpg"))
    if image is None or image.shape[:2] != (cam["image_height"], cam["image_width"]):
        raise ValueError("Missing calibration image or K/D image-size mismatch")
    ar = cv2.aruco
    codes = ar.getPredefinedDictionary(ar.DICT_5X5_50)
    board = ar.CharucoBoard((9, 9), 30, 22, codes)
    raw, ids, markers, mids = ar.CharucoDetector(board).detectBoard(image)
    if mids is None or sorted(mids.ravel()) != list(range(40)) or ids is None or sorted(ids.ravel()) != list(range(64)):
        raise ValueError("Expected the complete 40-marker, 64-corner board")
    aliases = []
    for size in (50, 100, 250, 1000):
        name = f"DICT_5X5_{size}"
        dictionary = ar.getPredefinedDictionary(getattr(ar, name))
        if np.array_equal(dictionary.bytesList[:40], codes.bytesList[:40]):
            aliases.append(name)
    raw = raw.reshape(-1, 2).astype(float)
    xy = board.getChessboardCorners()[ids.ravel(), :2].astype(float)
    uv = undistort(raw, K, D)
    Hb, mask = cv2.findHomography(uv, xy, cv2.RANSAC, 0.75)
    if Hb is None or mask.sum() < 58:
        raise ValueError("Insufficient ChArUco support")
    good = mask.ravel().astype(bool)
    # Verify all decoded cells and corner orientations, independently of ID sorting.
    marker_world = np.concatenate([board.getObjPoints()[i][:, :2] for i in mids.ravel()])
    marker_xy = warp(undistort(np.concatenate(markers), K, D), Hb)
    marker_errors = np.linalg.norm(marker_xy - marker_world, axis=1)
    if marker_errors.max() > 2:
        raise ValueError("Printed marker placement/size differs from board configuration")
    samples = plate_samples(image)
    tl, tr, br, origin = plate_corners([warp(undistort(s, K, D), Hb) for s in samples])
    ex = (tr - tl) / np.linalg.norm(tr - tl)
    ey = np.array([ex[1], -ex[0]])
    if ey @ (tl - origin) <= 0:
        ey *= -1
    rot = np.array([ex, ey])
    B = np.eye(3)
    B[:2, :2], B[:2, 2] = rot, -rot @ origin
    H = B @ Hb
    machine = warp(xy, B)
    obj = np.column_stack((machine[good], np.zeros(good.sum())))
    ok, rv, tv = cv2.solvePnP(obj, raw[good], K, D)
    if not ok:
        raise ValueError("PnP failed")
    R = cv2.Rodrigues(rv)[0]
    C = -R.T @ tv.ravel()
    pred = cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2)
    pose_error = stats(np.linalg.norm(pred - raw[good], axis=1))
    if C[2] <= 0 or np.min((obj @ R.T + tv.ravel())[:, 2]) <= 0 or pose_error["rms"] > 2:
        raise ValueError(f"Camera pose inconsistent: {C}, {pose_error}")
    errors = np.linalg.norm(warp(uv, H) - machine, axis=1)
    to_pixel = lambda p: plane_to_pixels(p, K, D, H, C, 0)
    board_corners = warp([[0, 0], [270, 0], [270, 270], [0, 270]], B)
    # Name the physical lower-left grid corner regardless of target rotation.
    grid_ll = board_corners[np.argmin(np.linalg.norm(board_corners, axis=1))]
    pose = dict(camera_center_C_xyz_mm=C.tolist(), rvec=rv.ravel().tolist(), t_mm=tv.ravel().tolist(),
                reprojection_px=pose_error)
    data = dict(source_image="charuco9x9.jpg", image_size=list(image.shape[1::-1]), z_mm=0,
                camera_calibration="../" + KD.name,
                charuco=dict(squares_x=9, squares_y=9, square_length_mm=30, marker_length_mm=22,
                             dictionary="DICT_5X5_50", equivalent_for_printed_ids=aliases,
                             marker_ids=sorted(map(int, mids.ravel())), corner_ids=ids.ravel().tolist(),
                             marker_corner_error_mm=stats(marker_errors), legacy=False),
                homography_undistorted_pixel_to_machine_mm=H.tolist(), board_to_machine=B.tolist(),
                fit_error_inlier_mm=stats(errors[good]), fit_error_all_mm=stats(errors),
                inliers=int(good.sum()), pose=pose, grid_lower_left_x0_y0_mm=grid_ll.tolist(),
                registration=dict(origin_raw_px=to_pixel([[0, 0]])[0].tolist(),
                                  method="left edge intersected with parallel to top edge through visible bottom-right tip",
                                  plate_corners_raw_px=plate_corners(samples).tolist(),
                                  grid_corners_machine_mm=board_corners.tolist()))
    canvas = image.copy()
    ar.drawDetectedMarkers(canvas, markers, mids)
    ar.drawDetectedCornersCharuco(canvas, raw.astype("float32").reshape(-1, 1, 2), ids)
    for s in samples:
        for u, v in np.rint(s).astype(int):
            cv2.circle(canvas, (u, v), 1, (0, 200, 255), -1)
    o, x, y = np.rint(to_pixel([[0, 0], [50, 0], [0, 50]])).astype(int)
    for end, label in [(o, "O"), (x, "+X"), (y, "+Y")]:
        cv2.arrowedLine(canvas, o, end, (255, 0, 255), 2)
        cv2.putText(canvas, label, end, 0, .65, (80, 0, 210), 2)
    if not cv2.imwrite(str(ROOT / "charuco9x9_debug.png"), canvas):
        raise OSError("Calibration debug write failed")
    save_json(ROOT / "homography_machine.json", data)
    print("inliers, H errors mm, pose errors px, grid origin mm:", good.sum(), stats(errors[good]), pose_error, grid_ll)


if __name__ == "__main__":
    main()
