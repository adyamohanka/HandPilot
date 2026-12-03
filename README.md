# HandPilot

Touchless computer control using hand gestures.
Camera → MediaPipe hand landmarks → custom ML gesture classifier → computer actions.

## Status
- [x] Webcam capture with OpenCV
- [x] Hand landmark tracking with MediaPipe
- [ ] Gesture dataset collection
- [ ] Custom gesture classifier
- [ ] Computer control
- [ ] Intent layer

## Setup
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## Run
    python day3_landmarks.py
