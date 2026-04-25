import cv2
from ultralytics import YOLO
import os

# 1. Load your new PPE model
MODEL_PATH = r"C:\Users\Harini\OneDrive\Desktop\ai_detection\ppe.pt"
model = YOLO(MODEL_PATH)

# 2. Define Safety Logic based on your model's classes
# 0: 'Hardhat', 7: 'Safety Vest' are SAFE
# 2: 'NO-Hardhat', 4: 'NO-Safety Vest' are UNSAFE
SAFE_CLASSES = {0, 7}
UNSAFE_CLASSES = {2, 3, 4}

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    results = model(frame, verbose=False)
    
    is_safe = True
    violations = []
    found_ppe = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            if conf < 0.4: continue

            # Logic for coloring boxes
            color = (0, 255, 0) # Default Green
            if cls_id in UNSAFE_CLASSES:
                color = (0, 0, 255) # Red for violations
                is_safe = False
                violations.append(label)
            elif cls_id in SAFE_CLASSES:
                found_ppe.append(label)

            # Draw Bounding Box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # --- HUD Display ---
    # Top Status Bar
    bg_color = (0, 150, 0) if is_safe else (0, 0, 150)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), bg_color, -1)
    
    status_text = "STATUS: PROTECTED" if is_safe else "STATUS: SAFETY VIOLATION"
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Display Warning Details
    if violations:
        warn_text = f"ALERT: {', '.join(set(violations))}"
        cv2.putText(frame, warn_text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Industrial PPE Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()