import cv2
import csv
import os
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# press a number key to start recording that gesture, SPACE to stop, q to quit
LABELS = {
    ord('0'): "open_palm",
    ord('1'): "fist",
    ord('2'): "pinch",
    ord('3'): "point",
    ord('4'): "thumbs_up",
}

CSV_FILE = "gesture_data.csv"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)


def normalize(hand):
    """Turn 21 landmarks into 63 numbers that don't depend on
    where the hand is in the frame or how big it looks."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand])
    pts = pts - pts[0]                  # make the wrist the origin
    scale = np.max(np.abs(pts))         # biggest value
    if scale > 0:
        pts = pts / scale               # squeeze values into -1..1
    return pts.flatten().tolist()


# create the file with a header row if it doesn't exist yet
new_file = not os.path.exists(CSV_FILE)
f = open(CSV_FILE, "a", newline="")
writer = csv.writer(f)
if new_file:
    header = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    writer.writerow(header + ["label"])

cap = cv2.VideoCapture(0)
current_label = None
counts = {name: 0 for name in LABELS.values()}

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

        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        # save one row per frame while recording
        if current_label:
            writer.writerow(normalize(hand) + [current_label])
            counts[current_label] += 1

    # on-screen info
    status = f"RECORDING: {current_label}" if current_label else "not recording"
    color = (0, 0, 255) if current_label else (200, 200, 200)
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    y = 80
    for name, c in counts.items():
        cv2.putText(frame, f"{name}: {c}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 25

    cv2.imshow("Day 5 - collect data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in LABELS:
        current_label = LABELS[key]
    elif key == 32:                     # space bar
        current_label = None

f.close()
cap.release()
cv2.destroyAllWindows()
