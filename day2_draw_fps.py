import cv2
import time

cap = cv2.VideoCapture(0)
prev_time = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape          # height, width, color channels

    # draw a green dot at the center of the frame
    center = (w // 2, h // 2)
    cv2.circle(frame, center, 15, (0, 255, 0), -1)

    # draw a blue box
    cv2.rectangle(frame, (50, 50), (250, 200), (255, 0, 0), 2)

    # calculate FPS (frames per second)
    now = time.time()
    fps = 1 / (now - prev_time) if prev_time else 0
    prev_time = now

    # write the FPS on the frame
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Day 2", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
