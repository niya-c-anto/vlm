import cv2
import time
import os
from collections import deque
from ultralytics import YOLO
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# -----------------------------
# CONFIG
# -----------------------------
IP_CAMERA_URL = "http://192.168.1.121:8080/video"  # Your IP camera URL
SUMMARY_INTERVAL = 30      # Generate VLM summary every 30 seconds
CONFIDENCE = 0.4           # YOLO confidence threshold
EVENT_FRAMES_DIR = "event_frames"

# Create directory for saving frames
os.makedirs(EVENT_FRAMES_DIR, exist_ok=True)

# -----------------------------
# LOAD YOLO MODEL
# -----------------------------
print("Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")
print("YOLO loaded!\n")

# -----------------------------
# LOAD MOONDREAM VLM
# -----------------------------
print("Loading Moondream VLM... (this may take a moment)")
model_id = "vikhyatk/moondream2"
revision = "2024-08-26"

tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
vlm_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    revision=revision,
    trust_remote_code=True,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map={"": "cuda"} if torch.cuda.is_available() else {"": "cpu"}
)

if torch.cuda.is_available():
    vlm_model = vlm_model.eval().cuda()
else:
    vlm_model = vlm_model.eval()

print("Moondream VLM loaded successfully!\n")

# -----------------------------
# VLM ANALYSIS FUNCTION
# -----------------------------
def analyze_frame_with_vlm(frame, people_count):
    """Analyze a frame using Moondream VLM"""
    try:
        # Convert OpenCV frame (BGR) to PIL Image (RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        # Encode image
        enc_image = vlm_model.encode_image(pil_image)
        
        # Create context-aware prompt
        prompt = (
            f"This is a cafe entrance. There are {people_count} people detected. "
            f"Describe the scene, what people are doing, and the overall atmosphere."
        )
        
        # Generate description
        description = vlm_model.answer_question(enc_image, prompt, tokenizer)
        
        return description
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
# CONNECT TO IP CAMERA
# -----------------------------
print(f"Connecting to IP camera: {IP_CAMERA_URL}")
cap = cv2.VideoCapture(IP_CAMERA_URL)

if not cap.isOpened():
    print("❌ ERROR: Cannot connect to IP camera!")
    print("Please check:")
    print("  1. Camera IP address is correct")
    print("  2. Camera app is running on your phone")
    print("  3. Both devices are on the same network")
    exit(1)

print("✅ Connected to IP camera successfully!\n")
print("=" * 60)
print("CAFE MONITORING SYSTEM WITH VLM")
print("=" * 60)
print("Press 'q' to quit")
print("=" * 60)

start_time = time.time()
last_summary_time = start_time
frame_count = 0

# -----------------------------
# MAIN LOOP
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Lost connection to camera, retrying...")
        time.sleep(1)
        continue
    
    frame_count += 1
    
    # Run YOLO tracking
    results = yolo_model.track(frame, persist=True, classes=[0], conf=CONFIDENCE, verbose=False)
    
    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes
        ids = boxes.id.cpu().numpy().astype(int)
        current_ids = set(ids)
        
        # ENTRY DETECTION
        for pid in current_ids - inside_ids:
            entry_time[pid] = time.time()
            events.append({
                "event": "entry",
                "id": pid,
                "time": time.time()
            })
            print(f"🟢 ENTRY: Person ID {pid} entered the cafe")
        
        # EXIT DETECTION
        for pid in inside_ids - current_ids:
            exit_time[pid] = time.time()
            events.append({
                "event": "exit",
                "id": pid,
                "time": time.time()
            })
            print(f"🔴 EXIT: Person ID {pid} exited the cafe")
        
        inside_ids = current_ids
        
        # Draw bounding boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Display people count
    cv2.putText(
        frame,
        f"People inside: {len(inside_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )
    
    # Display entry/exit counts
    total_entries = sum(1 for e in events if e["event"] == "entry")
    total_exits = sum(1 for e in events if e["event"] == "exit")
    
    cv2.putText(
        frame,
        f"Entries: {total_entries} | Exits: {total_exits}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )
    
    cv2.imshow("Cafe Monitoring with VLM", frame)
    
    # -----------------------------
    # PERIODIC VLM SUMMARY
    # -----------------------------
    current_time = time.time()
    if current_time - last_summary_time >= SUMMARY_INTERVAL:
        print("\n" + "=" * 60)
        print("🤖 GENERATING VLM SCENE ANALYSIS...")
        print("=" * 60)
        
        # Save current frame
        timestamp = int(time.time())
        frame_path = os.path.join(EVENT_FRAMES_DIR, f"summary_{timestamp}.jpg")
        cv2.imwrite(frame_path, frame)
        
        # Analyze with VLM
        vlm_description = analyze_frame_with_vlm(frame, len(inside_ids))
        
        print(f"\n📊 Statistics (last {SUMMARY_INTERVAL}s):")
        print(f"   - Entries: {total_entries}")
        print(f"   - Exits: {total_exits}")
        print(f"   - Currently inside: {len(inside_ids)}")
        print(f"\n🎥 VLM Scene Description:")
        print(f"   {vlm_description}")
        print("\n" + "=" * 60 + "\n")
        
        last_summary_time = current_time
        events.clear()
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\n✅ Cafe monitoring system stopped.")
