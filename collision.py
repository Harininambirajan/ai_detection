import cv2
import numpy as np
from ultralytics import YOLO

# Load trained model
model = YOLO(r'C:\Users\Harini\OneDrive\Desktop\ai_detection\yolov8n.pt')

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Advanced Collision Detection Started...")

prev_positions = {}

# Thresholds (you can tune)
IOU_THRESHOLD = 0.3
DISTANCE_THRESHOLD = 120
SPEED_THRESHOLD = 10

# ---------------- IoU FUNCTION ----------------
def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2

    xi1 = max(x1, x1_p)
    yi1 = max(y1, y1_p)
    xi2 = min(x2, x2_p)
    yi2 = min(y2, y2_p)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_p - x1_p) * (y2_p - y1_p)

    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0

    return inter_area / union_area

# ---------------- CENTER FUNCTION ----------------
def get_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2)//2, (y1 + y2)//2)

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    detections = []
    current_positions = {}

    # STEP 1: Collect detections
    for result in results:
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = get_center((x1, y1, x2, y2))

            detections.append((i, label, (x1, y1, x2, y2), center))
            current_positions[i] = center

    collision_detected = False

    # STEP 2: Compare all pairs
    for i in range(len(detections)):
        for j in range(i+1, len(detections)):

            id1, label1, box1, c1 = detections[i]
            id2, label2, box2, c2 = detections[j]

            # -------- DISTANCE --------
            distance = np.linalg.norm(np.array(c1) - np.array(c2))

            # -------- IoU --------
            iou = compute_iou(box1, box2)

            # -------- SPEED --------
            speed1 = 0
            speed2 = 0

            if id1 in prev_positions:
                speed1 = np.linalg.norm(np.array(c1) - np.array(prev_positions[id1]))

            if id2 in prev_positions:
                speed2 = np.linalg.norm(np.array(c2) - np.array(prev_positions[id2]))

            moving = (speed1 > SPEED_THRESHOLD or speed2 > SPEED_THRESHOLD)

            # -------- OBJECT TYPE LOGIC --------
            is_risky_pair = (
                (label1 == "person" and label2 != "person") or
                (label2 == "person" and label1 != "person") or
                (label1 != "person" and label2 != "person")
            )

            # -------- FINAL COLLISION CONDITION --------
            if ((iou > IOU_THRESHOLD or distance < DISTANCE_THRESHOLD)
                and moving and is_risky_pair):

                collision_detected = True

                # Draw connection line
                cv2.line(frame, c1, c2, (0, 0, 255), 2)

                # Debug info (important for viva)
                print(f"Collision Risk → IoU: {iou:.2f}, Dist: {distance:.2f}, Speed: {speed1:.2f}")

    # Save positions
    prev_positions = current_positions.copy()

    # STEP 3: Draw boxes
    for _, label, box, _ in detections:
        x1, y1, x2, y2 = box

        color = (0, 255, 0)
        if collision_detected:
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # STEP 4: UI Display
    if collision_detected:
        text = "WARNING: COLLISION RISK!"
        color = (0, 0, 255)
    else:
        text = "STATUS: SAFE"
        color = (0, 255, 0)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (20, 20, 20), -1)

    cv2.putText(frame, "INDUSTRIAL SAFETY SYSTEM",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, "Module: Collision Detection (Advanced)",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

    cv2.putText(frame, text,
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Collision Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()