import cv2
import time
import json
from collections import defaultdict, deque
from ultralytics import YOLO

# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = "input.mp4"   # change if needed
SUMMARY_INTERVAL = 30      # seconds

# -----------------------------
# LOAD YOLO
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# TRACKING DATA
# -----------------------------
entry_time = {}
exit_time = {}
inside_ids = set()
events = deque(maxlen=1000)

# -----------------------------
# SIMPLE VLM-LIKE LANGUAGE MODULE
# -----------------------------
def generate_scene_summary(events, current_count):
    if not events:
        return "The cafe is currently quiet with no recent activity."

    entries = sum(1 for e in events if e["event"] == "entry")
    exits = sum(1 for e in events if e["event"] == "exit")

    summary = (
        f"In the last {SUMMARY_INTERVAL} seconds, "
        f"{entries} people entered and {exits} people exited the cafe. "
        f"Currently, there are approximately {current_count} people inside. "
    )

    if entries > exits:
        summary += "The cafe appears to be getting busier."
    elif exits > entries:
        summary += "The crowd seems to be reducing."
    else:
        summary += "The footfall is stable."

    return summary

# -----------------------------
# VIDEO
# -----------------------------
cap = cv2.VideoCapture('http://192.168.1.121:8080/video')
start_time = time.time()
last_summary_time = start_time

# -----------------------------
# MAIN LOOP
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=[0], conf=0.4)

    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy().astype(int)

        current_ids = set(ids)

        # ENTRY
        for pid in current_ids - inside_ids:
            entry_time[pid] = time.time()
            events.append({
                "event": "entry",
                "id": pid,
                "time": time.time()
            })

        # EXIT
        for pid in inside_ids - current_ids:
            exit_time[pid] = time.time()
            events.append({
                "event": "exit",
                "id": pid,
                "time": time.time()
            })

        inside_ids = current_ids

    # DRAW COUNT
    cv2.putText(
        frame,
        f"People inside: {len(inside_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Cafe Monitoring", frame)

    # -----------------------------
    # PERIODIC SUMMARY
    # -----------------------------
    current_time = time.time()
    if current_time - last_summary_time >= SUMMARY_INTERVAL:
        summary = generate_scene_summary(events, len(inside_ids))
        print("\n[VLM SUMMARY]")
        print(summary)
        last_summary_time = current_time
        events.clear()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
