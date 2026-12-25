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

MARGIN = 0.2
CONF = 0.75
CLICK_STREAK = 3
TAB_STREAK = 10
TOGGLE_STREAK = 20
OPEN_STREAK = 25
CLICK_COOLDOWN = 0.4
DOUBLE_WINDOW = 1.2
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

history = deque(maxlen=2)
pos_hist = deque(maxlen=8)
cx, cy = pyautogui.position()
last_click = 0.0
last_tab = 0.0
prev_wrist_y = None
prev_gesture = None
streak = 0
fired = False
opened = False
enabled = False
fps = 0.0
t_prev = time.time()
ms_mp = 0.0
ms_clf = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    t0 = time.time()
    result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))
    ms_mp = 0.9 * ms_mp + 0.1 * (time.time() - t0) * 1000

    gesture = "no hand"
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        t1 = time.time()
        feats = to_features(normalize(hand)).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        ms_clf = 0.9 * ms_clf + 0.1 * (time.time() - t1) * 1000
        i = probs.argmax()
        label = model.classes_[i] if probs[i] >= CONF else "unsure"
        history.append(label)
        gesture = Counter(history).most_common(1)[0][0]

        if gesture == prev_gesture:
            streak += 1
        else:
            streak = 1
            fired = False
            opened = False
        prev_gesture = gesture
        now = time.time()

        if gesture == "fist" and streak >= TOGGLE_STREAK and not fired:
            enabled = not enabled
            fired = True
            cx, cy = pyautogui.position()

        if enabled:
            if gesture == "point" and streak >= 1:
                px, py = hand[8].x, hand[8].y
                nx = np.clip((px - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                ny = np.clip((py - MARGIN) / (1 - 2 * MARGIN), 0, 1)
                tx = np.clip(nx * SCREEN_W, 5, SCREEN_W - 5)
                ty = np.clip(ny * SCREEN_H, 5, SCREEN_H - 5)
                dist = np.hypot(tx - cx, ty - cy)
                alpha = float(np.clip(dist / 160.0, 0.12, 1.0))
                if dist > 2:
                    cx += alpha * (tx - cx)
                    cy += alpha * (ty - cy)
                    pyautogui.moveTo(cx, cy)
                    pos_hist.append((cx, cy))
            elif gesture == "pinch" and streak >= OPEN_STREAK and not opened:
                pyautogui.hotkey('command', 'o')
                opened = True
                fired = True
                last_click = now - DOUBLE_WINDOW
            elif gesture == "pinch" and streak >= CLICK_STREAK and not fired and now - last_click > CLICK_COOLDOWN:
                if now - last_click < DOUBLE_WINDOW:
                    pyautogui.hotkey('command', 'o')
                    last_click = now - DOUBLE_WINDOW
                else:
                    (pos_hist and pyautogui.moveTo(*pos_hist[0])); pyautogui.click()
                    last_click = now
                fired = True
            elif gesture == "thumbs_up" and streak >= TAB_STREAK and not fired and now - last_tab > TAB_COOLDOWN:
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

    status = "CONTROL ON  (hold fist to turn off)" if enabled else "CONTROL OFF  (hold fist to turn on)"
    cv2.putText(frame, f"{gesture}  x{streak}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    cv2.putText(frame, status, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS {fps:.0f}   mediapipe {ms_mp:.0f}ms   classifier {ms_clf:.0f}ms", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Day 8 - control", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        enabled = not enabled
        cx, cy = pyautogui.position()

cap.release()
cv2.destroyAllWindows()
