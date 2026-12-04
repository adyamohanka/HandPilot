import cv2
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

PINCH_THRESHOLD = 0.05   # smaller number = fingers must be closer

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        thumb = hand[4]    # thumb tip
        index = hand[8]    # index fingertip

        # distance between the two fingertips (x and y only)
        a = np.array([thumb.x, thumb.y])
        b = np.array([index.x, index.y])
        distance = np.linalg.norm(a - b)

        # pixel positions for drawing
        p1 = (int(thumb.x * w), int(thumb.y * h))
        p2 = (int(index.x * w), int(index.y * h))

        pinching = distance < PINCH_THRESHOLD
        color = (0, 255, 0) if pinching else (0, 0, 255)

        cv2.circle(frame, p1, 10, color, -1)
        cv2.circle(frame, p2, 10, color, -1)
        cv2.line(frame, p1, p2, color, 2)

        label = "PINCH" if pinching else "open"
        cv2.putText(frame, f"{label}  d={distance:.3f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Day 4 - pinch", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
