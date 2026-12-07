"""Capture consistent test images from a USB UVC camera with an optional ROI crop."""

import os
from datetime import datetime

import cv2


# Camera and output
CAM_INDEX = 1  # Often 0 is the built-in laptop camera and 1 is the first USB camera
SAVE_DIR = r"D:\sch\DATN\ver2.0\Test_Images"
SAVE_CROPPED_ONLY = True
WIDTH, HEIGHT, FPS = 1920, 1080, 30

# Manual camera settings. UVC drivers can ignore unsupported controls; the
# startup log reports which values the camera accepted.
LOCK_CAMERA = True
EXPOSURE_VALUE = -5       # Less negative usually means a brighter image on DirectShow
WB_TEMPERATURE = 4500     # Kelvin
DISABLE_AUTOFOCUS = True
SHARPNESS = 0             # Set to the lowest supported value to reduce edge enhancement

PREVIEW_WIDTH = 1280
os.makedirs(SAVE_DIR, exist_ok=True)


def set_camera_property(cap, name, prop, value):
    accepted = cap.set(prop, value)
    actual = cap.get(prop)
    print(f"{name}: requested={value}, camera reports={actual:g}, set={accepted}")


print("Searching camera indexes 0-5 (close this probe before opening the selected camera)...")
available_cameras = []
for camera_index in range(6):
    probe = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if probe.isOpened():
        probe.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        probe.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        probe.set(cv2.CAP_PROP_FPS, FPS)
        ok, _ = probe.read()
        if ok:
            available_cameras.append(camera_index)
            print(
                f"  Index {camera_index}: "
                f"{probe.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
                f"{probe.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} @ "
                f"{probe.get(cv2.CAP_PROP_FPS):g} fps"
            )
    probe.release()

if CAM_INDEX not in available_cameras:
    raise RuntimeError(
        f"Configured camera index {CAM_INDEX} is unavailable. "
        f"Available indexes: {available_cameras}; change CAM_INDEX near the top of this file."
    )

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open camera index {CAM_INDEX}. Close other camera apps or try another index."
    )

# Request MJPG to improve the chance of getting 1080p at 30 fps over USB.
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)
print(
    "Camera stream: "
    f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
    f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} @ {cap.get(cv2.CAP_PROP_FPS):g} fps"
)

if LOCK_CAMERA:
    set_camera_property(cap, "Auto exposure (manual=0.25 on many DirectShow drivers)",
                        cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    set_camera_property(cap, "Exposure", cv2.CAP_PROP_EXPOSURE, EXPOSURE_VALUE)
    set_camera_property(cap, "Auto white balance", cv2.CAP_PROP_AUTO_WB, 0)
    set_camera_property(cap, "White balance temperature", cv2.CAP_PROP_WB_TEMPERATURE,
                        WB_TEMPERATURE)

if DISABLE_AUTOFOCUS:
    set_camera_property(cap, "Autofocus off", cv2.CAP_PROP_AUTOFOCUS, 0)

# Sharpness is standardized in OpenCV, but support and value range depend on
# the camera driver. Noise reduction / skin smoothing has no generic OpenCV
# control; if the camera applies it internally, turn it off in its UVC settings.
set_camera_property(cap, "Sharpness", cv2.CAP_PROP_SHARPNESS, SHARPNESS)
print("Note: OpenCV cannot disable a camera's proprietary smoothing/noise-reduction control.")

roi = None  # ROI coordinates in the original camera frame: (x1, y1, x2, y2)
drawing = False
start_x = start_y = 0
preview_scale = 1.0


def mouse_callback(event, x, y, _flags, _param):
    global roi, drawing, start_x, start_y
    # Mouse coordinates are in the resized preview; convert them to source pixels.
    source_x = round(x / preview_scale)
    source_y = round(y / preview_scale)
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = source_x, source_y
        roi = (start_x, start_y, start_x, start_y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        roi = (min(start_x, source_x), min(start_y, source_y),
               max(start_x, source_x), max(start_y, source_y))
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        roi = (min(start_x, source_x), min(start_y, source_y),
               max(start_x, source_x), max(start_y, source_y))
        if roi[2] - roi[0] < 10 or roi[3] - roi[1] < 10:
            roi = None


window_name = "Ugreen USB camera | drag to crop"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, PREVIEW_WIDTH, round(PREVIEW_WIDTH * HEIGHT / WIDTH))
cv2.setMouseCallback(window_name, mouse_callback)

print("\nControls: drag left mouse to select crop | SPACE/S save | R reset crop | Q/ESC quit")
print(f"Saving to: {SAVE_DIR}")
count = 0

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.")
            break

        frame_h, frame_w = frame.shape[:2]
        preview_scale = min(PREVIEW_WIDTH / frame_w, 1.0)
        preview = cv2.resize(frame, None, fx=preview_scale, fy=preview_scale,
                             interpolation=cv2.INTER_AREA)

        if roi is not None:
            x1, y1, x2, y2 = roi
            cv2.rectangle(preview,
                          (round(x1 * preview_scale), round(y1 * preview_scale)),
                          (round(x2 * preview_scale), round(y2 * preview_scale)),
                          (0, 255, 0), 2)
            cv2.putText(preview, f"Crop: {x2-x1}x{y2-y1}px",
                        (round(x1 * preview_scale), max(round(y1 * preview_scale) - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(window_name, preview)
        key = cv2.waitKey(1) & 0xFF

        if key in (32, ord("s")):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            if roi is not None and SAVE_CROPPED_ONLY:
                x1, y1, x2, y2 = roi
                image = frame[y1:y2, x1:x2]
                filename = f"crop_{timestamp}.jpg"
            else:
                image = frame
                filename = f"full_{timestamp}.jpg"
            path = os.path.join(SAVE_DIR, filename)
            if cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 98]):
                count += 1
                print(f"[{count}] Saved {path} ({image.shape[1]}x{image.shape[0]})")
            else:
                print(f"Could not save {path}")
        elif key == ord("r"):
            roi = None
            print("Crop selection cleared.")
        elif key in (ord("q"), 27):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
