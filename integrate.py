import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import time
import torch
import sys

# Add backend to path for AlertClient import
sys.path.insert(0, '../backend')
try:
    from alert_client import AlertClient
except ImportError:
    print("⚠️  AlertClient not available - alerts will not be sent to backend")
    AlertClient = None

# ─── 1. INITIALIZE ALERT CLIENT ──────────────────────────────────────────
if AlertClient:
    try:
        client = AlertClient("http://localhost:5000")
        backend_connected = True
        print("✅ Connected to backend server")
    except Exception as e:
        backend_connected = False
        print(f"⚠️  Could not connect to backend: {e}")
        print("   Alerts will be displayed locally only")
else:
    backend_connected = False

# ─── 2. LOAD MODELS ──────────────────────────────────────────────────────
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Loading Models on {device}... Please wait.")

# Loading 3 models (Pose handles person detection, saving RAM)
model_fire = YOLO(r"../models/best.pt").to(device)
model_ppe  = YOLO(r"../models/ppe.pt").to(device)
model_pose = YOLO(r"../models/yolov8n-pose.pt").to(device)
print("All models loaded successfully!")

# ─── 2. UTILITY FUNCTIONS ────────────────────────────────────────────────
def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    xi1, yi1 = max(x1, x1_p), max(y1, y1_p)
    xi2, yi2 = min(x2, x2_p), min(y2, y2_p)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_p - x1_p) * (y2_p - y1_p)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def is_fall_detected(kps, bbox):
    """
    Logic: A person is fallen if hips are nearly level with shoulders 
    AND the bounding box is horizontally oriented (Width > Height).
    """
    try:
        # Keypoints: 5,6 are shoulders | 11,12 are hips
        shoulder_y = (kps[5][1] + kps[6][1]) / 2
        hip_y = (kps[11][1] + kps[12][1]) / 2
        
        # BBox shape
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        aspect_ratio = w / h if h > 0 else 0

        # Refined thresholds:
        # 1. Hips are very close to shoulder height (lying down)
        # 2. Aspect ratio > 1.5 (very flat/wide)
        if (abs(shoulder_y - hip_y) < 50) and (aspect_ratio > 1.5):
            return True
    except:
        return False
    return False

# ─── 3. SYSTEM CONFIGURATION ─────────────────────────────────────────────
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Deques to stabilize detections (avoids flickering)
fall_buffer = deque(maxlen=5) 
fire_buffer = deque(maxlen=10)
last_fire_time = 0
frame_count = 0
active_violations = []

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame_count += 1
    # Process every 2nd frame for speed
    if frame_count % 2 == 0:
        res_fire = model_fire(frame, verbose=False, conf=0.6)
        res_ppe  = model_ppe(frame, verbose=False, conf=0.45)
        res_pose = model_pose(frame, verbose=False, conf=0.45)

        current_alerts = []
        raw_fall = False
        collision_active = False
        ppe_list = []

        # 1. Fire Detection
        fire_detected = any(len(r.boxes) > 0 for r in res_fire)
        if fire_detected: last_fire_time = time.time()
        if (time.time() - last_fire_time < 3):
            current_alerts.append("!!! EMERGENCY: FIRE !!!")
            if backend_connected:
                try:
                    client.fire_alert("Fire and smoke detected in monitoring area")
                except Exception as e:
                    print(f"Error sending fire alert: {e}")

        # 2. Pose (Fall & Collision)
        if res_pose[0].keypoints is not None:
            poses = res_pose[0].keypoints.xy.cpu().numpy()
            bboxes = res_pose[0].boxes.xyxy.cpu().numpy()

            for i in range(len(poses)):
                if is_fall_detected(poses[i], bboxes[i]):
                    raw_fall = True
                
                # Check Collision with others
                for j in range(i + 1, len(poses)):
                    if compute_iou(bboxes[i], bboxes[j]) > 0.3:
                        collision_active = True

        # Only trigger Fall Alert if detected in 4 out of 5 last checks
        fall_buffer.append(raw_fall)
        if sum(fall_buffer) >= 4:
            current_alerts.append("ALERT: WORKER FALL")
            if backend_connected:
                try:
                    client.fall_alert("Worker fall detected - immediate assistance required")
                except Exception as e:
                    print(f"Error sending fall alert: {e}")

        if collision_active:
            current_alerts.append("WARNING: COLLISION")
            if backend_connected:
                try:
                    client.collision_alert("Potential collision between objects or workers detected")
                except Exception as e:
                    print(f"Error sending collision alert: {e}")

        # 3. PPE Detection
        for box in res_ppe[0].boxes:
            cls = int(box.cls[0])
            if cls in [2, 3, 4]: # Indices for NO-Hardhat, NO-Mask, NO-Vest
                ppe_list.append(model_ppe.names[cls].upper())
        
        for p in set(ppe_list):
            ppe_msg = f"MISSING: {p}"
            current_alerts.append(ppe_msg)
            if backend_connected:
                try:
                    client.ppe_alert(f"Worker missing {p.lower()}")
                except Exception as e:
                    print(f"Error sending PPE alert: {e}")

        active_violations = current_alerts

    # ─── 4. UI OVERLAY ─────────────────────────────────────────────────────
    # Draw background for HUD
    h_bg = 40 + (len(active_violations) * 35) if active_violations else 80
    cv2.rectangle(frame, (0, 0), (frame.shape[1], h_bg), (15, 15, 15), -1)
    
    cv2.putText(frame, "AI INDUSTRIAL SAFETY MONITOR", (15, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    if not active_violations:
        cv2.putText(frame, "STATUS: SYSTEM CLEAR", (15, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        for i, alert in enumerate(active_violations):
            # Fire/Fall get RED, others get ORANGE
            color = (0, 0, 255) if ("FIRE" in alert or "FALL" in alert) else (0, 165, 255)
            cv2.putText(frame, alert, (15, 65 + (i * 35)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Safety Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()