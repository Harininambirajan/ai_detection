import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import time

MODEL_PATH = r"C:\Users\Harini\OneDrive\Desktop\ai_detection\best.pt"
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)

FIRE_CONF = 0.75
SMOKE_CONF = 0.65
HIGH_CONF = 0.90

FRAME_WINDOW = 10
DETECTION_THRESHOLD = 3   

HOLD_TIME = 3  

detections = deque(maxlen=FRAME_WINDOW)
prev_gray = None

last_detected_time = 0

print("🔥 Fire & Smoke Detection Started... Press 'Q' to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    display_frame = frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)

    motion_score = 0
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = np.mean(diff)
    prev_gray = gray

    results = model(frame, imgsz=640, verbose=False)

    detected = False

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label_name = model.names[cls].lower()

            if label_name == "smoke":
                if conf < SMOKE_CONF:
                    continue
            else:
                if conf < FIRE_CONF:
                    continue

            if brightness > 220 and conf < HIGH_CONF:
                continue

            if motion_score < 1.5 and conf < 0.8:
                continue

            detected = True
            last_detected_time = time.time()

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"{label_name} {conf:.2f}"

            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(display_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    detections.append(1 if detected else 0)

    current_time = time.time()

    if sum(detections) >= DETECTION_THRESHOLD or (current_time - last_detected_time < HOLD_TIME):
        status = "FIRE AND SMOKE DETECTED"
        color = (0, 0, 255)
    else:
        status = "SYSTEM NORMAL"
        color = (0, 255, 0)

    cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 90), (30, 30, 30), -1)

    cv2.putText(display_frame, status, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.putText(display_frame,
                f"Motion:{motion_score:.1f} Bright:{brightness:.0f}",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1)

    cv2.imshow("Industrial Fire Monitor (Stable)", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()