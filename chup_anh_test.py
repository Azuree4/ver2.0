import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Không mở được camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Mở bảng điều khiển driver camera
cap.set(cv2.CAP_PROP_SETTINGS, 0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    preview = cv2.resize(frame, (960, 540))
    cv2.imshow("UGREEN CM678", preview)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()