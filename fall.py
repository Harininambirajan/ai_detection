import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO(r'C:\Users\Harini\OneDrive\Desktop\ai_detection\yolov8n-pose.pt')

print("Model loaded! Opening webcam...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

def is_fall(keypoints):
    try:
        left_shoulder  = keypoints[5]
        right_shoulder = keypoints[6]
        left_hip       = keypoints[11]
        right_hip      = keypoints[12]

        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_y      = (left_hip[1]      + right_hip[1])      / 2

        if hip_y < shoulder_y + 20:
            return True
        return False
    except:
        return False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    fall_detected = False

    for result in results:
        if result.keypoints is not None:
            for person_kps in result.keypoints.xy:
                kps = person_kps.cpu().numpy()

                if is_fall(kps):
                    fall_detected = True
                for kp in kps:
                    x, y = int(kp[0]), int(kp[1])
                    if x > 0 and y > 0:
                        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 0, 255) if fall_detected else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


    cv2.rectangle(frame, (0, 0), (frame.shape[1], 95), (20, 20, 20), -1)
    cv2.putText(frame, "INDUSTRIAL SAFETY SYSTEM",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "Module 2: Worker Fall Detection",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    if fall_detected:
        alert = "WARNING: FALL DETECTED!"
        color = (0, 0, 255)
    else:
        alert = "STATUS: NORMAL"
        color = (0, 255, 0)

    cv2.putText(frame, alert,
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Industrial Safety - Fall Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()