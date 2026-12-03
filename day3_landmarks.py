import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # MediaPipe wants RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp_ms = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]      # 21 landmarks

        for i, lm in enumerate(hand):
            # lm.x and lm.y are between 0 and 1, so scale to pixels
            px, py = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

        # print the index fingertip (landmark 8)
        tip = hand[8]
        print(f"index tip: x={tip.x:.2f}, y={tip.y:.2f}, z={tip.z:.2f}")

    cv2.imshow("Day 3 - landmarks", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
