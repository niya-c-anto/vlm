import cv2
import numpy as np
from ultralytics import YOLO
import cv2
import os
import time 
event_img_path = f"event_frames/event_{int(time.time())}.jpg"
import cv2

cap = cv2.VideoCapture(0)  # 0 = default camera

while True:
    ret, frame = cap.read()  # frame comes from here
    if not ret:
        break

    # --- YOLO detection code here ---
    # For example:
    # results = yolo_model(frame)
    # if entry_detected:
    #     save frame for VLM

    # Example of saving event frame
    import os
    os.makedirs("event_frames", exist_ok=True)
    event_img_path = f"event_frames/event_{int(time.time())}.jpg"
    cv2.imwrite(event_img_path, frame)


# Make sure folder exists
os.makedirs("event_frames", exist_ok=True)

# When someone enters/exits
event_img_path = f"event_frames/event_{int(time.time())}.jpg"
cv2.imwrite(event_img_path, frame)

# Trigger Moondream
os.system(f"python vlm_moondream.py {event_img_path}")


# -----------------------------
# CONFIGURATION
# -----------------------------
VIDEO_URL = "http://192.168.1.121:8080/video"  # replace PHONE_IP
ENTRY_LINE_Y = 300     # adjust based on camera view
CONFIDENCE = 0.3
MAX_DISTANCE = 50      # max distance to match same person

# -----------------------------
# LOAD MODEL
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# SIMPLE TRACKER
# -----------------------------
next_id = 0
objects = {}  # id: (x, y)
previous_positions = {}

entry_count = 0
exit_count = 0

# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture(VIDEO_URL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # Draw entry/exit line
    cv2.line(frame, (0, ENTRY_LINE_Y), (w, ENTRY_LINE_Y), (0, 255, 255), 2)

    # YOLO Detection
    results = model(frame, conf=CONFIDENCE, verbose=False)
    detections = []

    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls == 0:  # person class
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            detections.append((cx, cy, x1, y1, x2, y2))

    # -----------------------------
    # TRACKING
    # -----------------------------
    new_objects = {}

    for cx, cy, x1, y1, x2, y2 in detections:
        matched = False

        for obj_id, (px, py) in objects.items():
            dist = np.linalg.norm(np.array([cx, cy]) - np.array([px, py]))
            if dist < MAX_DISTANCE:
                new_objects[obj_id] = (cx, cy)
                matched = True

                # ENTRY / EXIT LOGIC
                prev_y = previous_positions[obj_id][1]

                if prev_y < ENTRY_LINE_Y and cy > ENTRY_LINE_Y:
                    entry_count += 1
                    print(f"🟢 ENTRY detected (ID {obj_id})")

                elif prev_y > ENTRY_LINE_Y and cy < ENTRY_LINE_Y:
                    exit_count += 1
                    print(f"🔴 EXIT detected (ID {obj_id})")

                previous_positions[obj_id] = (cx, cy)
                break

        if not matched:
            new_objects[next_id] = (cx, cy)
            previous_positions[next_id] = (cx, cy)
            next_id += 1

        # Draw bounding box & centroid
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    objects = new_objects

    # Display counts
    cv2.putText(frame, f"Entries: {entry_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Exits: {exit_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Cafe Entry / Exit Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
