import cv2
import time
import os
import threading
from vlm_moondream import analyze_image

# -----------------------------
# CONFIG
# -----------------------------
# IP_CAMERA_URL = "http://192.168.1.121:8080/video"
SUMMARY_INTERVAL = 10      # Generate VLM summary every 10 seconds
EVENT_FRAMES_DIR = "event_frames"

os.makedirs(EVENT_FRAMES_DIR, exist_ok=True)

# -----------------------------
# CONNECT TO CAMERA
# -----------------------------
print("Connecting to system camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ERROR: Cannot connect to system camera!")
    exit(1)
else:
    print("✅ Connected to system camera successfully!")

print("=" * 60)
print("CAFE MONITORING SYSTEM (MOONDREAM ONLY)")
print("=" * 60)
print("Press 'q' to quit")
print("=" * 60)

start_time = time.time()
last_summary_time = start_time
last_vlm_text = "Waiting for Moondream analysis..."
is_analyzing = False

def run_analysis(frame_path):
    global last_vlm_text, is_analyzing
    try:
        # Prompt Moondream to describe the scene and count people
        prompt = "Describe this cafe scene. How many people are there and what are they doing? Be concise."
        description = analyze_image(frame_path, prompt)
        last_vlm_text = description
        print(f"\n✅ Moondream Analysis: {description}")
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
    finally:
        is_analyzing = False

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
    current_time = time.time()

    # -----------------------------
    # PERIODIC VLM SUMMARY
    # -----------------------------
    if current_time - last_summary_time >= SUMMARY_INTERVAL and not is_analyzing:
        print("\n" + "=" * 60)
        print("🤖 STARTING MOONDREAM ANALYSIS...")
        
        # Save frame
        timestamp = int(time.time())
        frame_path = os.path.join(EVENT_FRAMES_DIR, f"summary_{timestamp}.jpg")
        cv2.imwrite(frame_path, frame)
        
        # Run analysis in a separate thread to prevent freezing the video
        is_analyzing = True
        analysis_thread = threading.Thread(target=run_analysis, args=(frame_path,))
        analysis_thread.start()
        
        last_summary_time = current_time

    # -----------------------------
    # DISPLAY VLM TEXT ON SCREEN
    # -----------------------------
    if last_vlm_text:
        # Create a semi-transparent background for text
        overlay = frame.copy()
        # Bottom area for text
        cv2.rectangle(overlay, (0, h-100), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Wrap text to fit screen
        font_scale = 0.6
        thickness = 1
        color = (255, 255, 255)
        y_pos = h - 70
        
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

    # Show status indicator
    if is_analyzing:
        cv2.circle(frame, (w - 30, 30), 10, (0, 0, 255), -1) # Red dot for "Thinking"
        cv2.putText(frame, "Thinking...", (w - 130, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Cafe Monitoring (Moondream Only)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
