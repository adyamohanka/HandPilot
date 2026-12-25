import cv2, time, joblib
import numpy as np
import pyautogui
from collections import deque, Counter
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from utils import normalize, to_features

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
SCREEN_W, SCREEN_H = pyautogui.size()

SMOOTH = 2
MARGIN = 0.25
CONF = 0.75
CLICK_STREAK = 6
TAB_STREAK = 10
CLICK_COOLDOWN = 0.8
TAB_COOLDOWN = 2.0
SCROLL_GAIN = 1500

model = joblib.load("gesture_model.pkl")
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

history = deque(maxlen=3)
cx, cy = pyautogui.position()
last_click = 0.0
last_tab = 0.0
prev_wrist_y = None
prev_gesture = None
streak = 0
fired = False
enabled = False
app_switch = False
fps = 0.0
t_prev = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

    gesture = "no hand"
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        feats = to_features(normalize(hand)).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        i = probs.argmax()
        label = model.classes_[i] if probs[i] >= CONF else "unsure"
        history.append(label)
        gesture = Counter(history).most_common(1)[0][0]

        if gesture == prev_gesture:
            streak += 1
        else:
            streak = 1
            fired = False
        prev_gesture = gesture
        now = time.time()

        if enabled:
            if gesture == "point" and streak >= 2:
                px, py = hand[5].x, hand[5].y
                nx = np.clip((px - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                ny = np.clip((py - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                tx = np.clip(nx * SCREEN_W, 5, SCREEN_W - 5)
                ty = np.clip(ny * SCREEN_H, 5, SCREEN_H - 5)
                cx += (tx - cx) / SMOOTH
                cy += (ty - cy) / SMOOTH
                pyautogui.moveTo(cx, cy)
            elif gesture == "pinch" and streak >= CLICK_STREAK and not fired and now - last_click > CLICK_COOLDOWN:
                pyautogui.click()
                fired = True
                last_click = now
            elif gesture == "thumbs_up" and app_switch and streak >= TAB_STREAK and not fired and now - last_tab > TAB_COOLDOWN:
                pyautogui.hotkey("command", "tab")
                fired = True
                last_tab = now

            if gesture == "open_palm" and streak >= 3:
                wy = hand[0].y
                if prev_wrist_y is not None:
                    amount = int(-(wy - prev_wrist_y) * SCROLL_GAIN)
                    if amount != 0:
                        pyautogui.scroll(amount)
                prev_wrist_y = wy
            else:
                prev_wrist_y = None
    else:
        history.clear()
        prev_gesture = None
        streak = 0
        fired = False
        prev_wrist_y = None

    t_now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
    t_prev = t_now

    status = "CONTROL ON" if enabled else "CONTROL OFF (press c)"
    extra = "app switch ON" if app_switch else "app switch OFF (press t)"
    cv2.putText(frame, f"{gesture}  x{streak}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    cv2.putText(frame, status, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, extra, (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS {fps:.0f}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Day 8 - control", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        enabled = not enabled
        cx, cy = pyautogui.position()
    if key == ord("t"):
        app_switch = not app_switch

cap.release()
cv2.destroyAllWindows()
