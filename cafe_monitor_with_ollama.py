import cv2
import time
import os
import base64
from collections import deque
from ultralytics import YOLO
import requests
import json

# -----------------------------
# CONFIG
# -----------------------------
IP_CAMERA_URL = "http://192.168.1.121:8080/video"
SUMMARY_INTERVAL = 10      # Generate VLM summary every 10 seconds (Faster for testing)
CONFIDENCE = 0.4
EVENT_FRAMES_DIR = "event_frames"

# Ollama API settings (local LLaVA model)
OLLAMA_API = "http://localhost:11434/api/generate"
VLM_MODEL = "llava"  

os.makedirs(EVENT_FRAMES_DIR, exist_ok=True)

# -----------------------------
# CHECK OLLAMA STATUS
# -----------------------------
print("Checking if Ollama is running...")
try:
    requests.get("http://localhost:11434", timeout=2)
    print("✅ Ollama is running!")
except:
    print("⚠️ WARNING: Ollama is NOT running or not accessible.")
    print("   Please run 'ollama serve' or start the Ollama app.")
    print("   VLM descriptions will NOT work without it.")

# -----------------------------
# LOAD YOLO
# -----------------------------
print("Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")
print("✅ YOLO loaded!\n")

# -----------------------------
# VLM FUNCTION USING OLLAMA
# -----------------------------
def analyze_with_vlm(image_path, people_count):
    """Analyze image using Ollama's LLaVA model"""
    try:
        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Create prompt
        prompt = f"""You are analyzing a cafe entrance camera feed. 
There are {people_count} people currently detected.
Describe what you see in the scene: what are people doing, their positions, 
the overall atmosphere, and any notable activities. Keep it concise (2-3 sentences)."""

        # Call Ollama API
        payload = {
            "model": VLM_MODEL,
            "prompt": prompt,
            "images": [image_data],
            "stream": False
        }
        
        response = requests.post(OLLAMA_API, json=payload, timeout=90)
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', 'No description available')
        else:
            return f"VLM Error: Status {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        return "⚠️ Ollama not running. Install with: 'ollama run llava'"
    except Exception as e:
        return f"VLM Error: {str(e)}"

# -----------------------------
# TRACKING DATA
# -----------------------------
entry_time = {}
exit_time = {}
inside_ids = set()
events = deque(maxlen=1000)

# -----------------------------
# CONNECT TO CAMERA
# -----------------------------
print(f"Connecting to IP camera: {IP_CAMERA_URL}")

# Diagnostic check for IP camera
try:
    print("   Pinging camera URL...")
    requests.get(IP_CAMERA_URL, timeout=3, stream=True)
    print("   ✅ Camera URL is reachable!")
except Exception as e:
    print(f"   ⚠️ WARNING: Could not reach camera URL: {str(e)}")
    print("   Make sure the IP Webcam app is running and the IP is correct.")

cap = cv2.VideoCapture(IP_CAMERA_URL)

if not cap.isOpened():
    print("❌ ERROR: Cannot connect to IP camera stream!")
    print("🔄 Trying local webcam (0) instead...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ERROR: Cannot connect to any camera!")
        exit(1)
    print("✅ Connected to local webcam (0)")
else:
    print("✅ Connected to IP camera successfully!")
print("=" * 60)
print("CAFE MONITORING SYSTEM WITH VLM")
print("=" * 60)
print("Press 'q' to quit")
print("=" * 60)

start_time = time.time()
last_summary_time = start_time
last_vlm_text = "Waiting for AI analysis..."

# -----------------------------
# MAIN LOOP
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Lost connection to camera, retrying...")
        time.sleep(1)
        continue
    
    h, w, _ = frame.shape
    
    # Run YOLO tracking
    results = yolo_model.track(frame, persist=True, classes=[0], conf=CONFIDENCE, verbose=False)
    
    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy().astype(int)
        current_ids = set(ids)
        
        # ENTRY DETECTION
        for pid in current_ids - inside_ids:
            entry_time[pid] = time.time()
            events.append({"event": "entry", "id": pid, "time": time.time()})
            print(f"🟢 ENTRY: Person ID {pid} entered the cafe")
        
        # EXIT DETECTION
        for pid in inside_ids - current_ids:
            exit_time[pid] = time.time()
            events.append({"event": "exit", "id": pid, "time": time.time()})
            print(f"🔴 EXIT: Person ID {pid} exited the cafe")
        
        inside_ids = current_ids
        
        # Draw bounding boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Display info
    cv2.putText(frame, f"People inside: {len(inside_ids)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    
    total_entries = sum(1 for e in events if e["event"] == "entry")
    total_exits = sum(1 for e in events if e["event"] == "exit")
    
    cv2.putText(frame, f"Entries: {total_entries} | Exits: {total_exits}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    cv2.imshow("Cafe Monitoring with VLM", frame)
    
    # -----------------------------
    # PERIODIC VLM SUMMARY
    # -----------------------------
    current_time = time.time()
    if current_time - last_summary_time >= SUMMARY_INTERVAL:
        print("\n" + "=" * 60, flush=True)
        print("🤖 GENERATING VLM SCENE ANALYSIS...", flush=True)
        
        # Save frame
        timestamp = int(time.time())
        frame_path = os.path.join(EVENT_FRAMES_DIR, f"summary_{timestamp}.jpg")
        cv2.imwrite(frame_path, frame)
        print(f"📸 Frame saved: {frame_path}", flush=True)
        
        # Analyze with VLM
        print("⏳ Asking AI to describe scene...", flush=True)
        
        # Run in a way that doesn't freeze video (simple blocking for now, but fast with Ollama)
        vlm_description = analyze_with_vlm(frame_path, len(inside_ids))
        
        # Update global description for display
        last_vlm_text = vlm_description
        print(f"✅ AI Answer: {vlm_description}", flush=True)
        
        last_summary_time = current_time
        events.clear()

    # -----------------------------
    # DISPLAY VLM TEXT ON SCREEN
    # -----------------------------
    if last_vlm_text:
        # Create a semi-transparent background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-120), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Wrap text to fit screen
        font_scale = 0.6
        thickness = 1
        color = (255, 255, 255)
        y_pos = h - 90
        
        # Simple word wrap
        words = last_vlm_text.split()
        line = "AI: "
        for word in words:
            test_line = line + word + " "
            (text_w, _), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if text_w > w - 20:
                cv2.putText(frame, line, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
                line = word + " "
                y_pos += 25
            else:
                line = test_line
        cv2.putText(frame, line, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    cv2.imshow("Cafe Monitoring with VLM", frame)
