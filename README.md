# Cafe Monitoring System with Vision Language Model (VLM)

A real-time cafe entrance monitoring system that uses:
- **IP Camera** for video streaming
- **YOLOv8** for person detection and tracking
- **Moondream2 VLM** for intelligent scene analysis

## 🎯 Features

✅ Real-time person detection and tracking  
✅ Entry/Exit counting  
✅ People count inside cafe  
✅ AI-powered scene descriptions every 30 seconds  
✅ Event frame capture  

## 📁 Files Overview

### Main Files:
- **`cafe_monitor_with_vlm.py`** - 🌟 **USE THIS!** Complete integrated system with IP camera + VLM
- **`vlm_moondream.py`** - Standalone VLM script for analyzing saved images
- **`entry_exit_tracking_with_vlm.py`** - Basic tracking with simple text summaries (no real VLM)
- **`entry_exit_tracking.py`** - Entry/exit tracking without VLM
- **`camera_test.py`** - Simple script to test IP camera connection

### Directories:
- **`event_frames/`** - Saved frames from detection events

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install opencv-python ultralytics torch transformers pillow
```

### 2. Setup IP Camera

- Install **IP Webcam** or **DroidCam** on your phone
- Start the camera server
- Note the IP address (currently set to `192.168.1.121:8080`)
- Make sure your computer and phone are on the same WiFi network

### 3. Run the System

**Option A: Full VLM System (Recommended)**
```bash
python cafe_monitor_with_vlm.py
```

**Option B: Test Camera First**
```bash
python camera_test.py
```

**Option C: Analyze a Saved Image**
```bash
python vlm_moondream.py event_frames/event_12345.jpg
```

## ⚙️ Configuration

Edit these variables in `cafe_monitor_with_vlm.py`:

```python
IP_CAMERA_URL = "http://192.168.1.121:8080/video"  # Your camera URL
SUMMARY_INTERVAL = 30      # VLM analysis interval (seconds)
CONFIDENCE = 0.4           # YOLO detection confidence
```

## 🎮 Controls

- Press **`q`** to quit the application
- Press **`ESC`** to quit (in camera_test.py)

## 📊 What You'll See

### Console Output:
```
🟢 ENTRY: Person ID 1 entered the cafe
🔴 EXIT: Person ID 2 exited the cafe

============================================================
🤖 GENERATING VLM SCENE ANALYSIS...
============================================================

📊 Statistics (last 30s):
   - Entries: 3
   - Exits: 1
   - Currently inside: 5

🎥 VLM Scene Description:
   The cafe entrance shows moderate activity with 5 people visible.
   Two people are standing near the door, while others are seated...

============================================================
```

### Video Display:
- Green bounding boxes around detected people
- People count overlay
- Entry/Exit statistics

## 🔧 Troubleshooting

### Camera Connection Issues:
1. Verify IP address is correct
2. Check both devices are on same WiFi
3. Try accessing `http://192.168.1.121:8080` in your browser
4. Disable firewall temporarily

### Model Loading Issues:
- First run will download models (may take time)
- Requires ~2GB disk space for models
- GPU recommended but CPU works (slower)

### Performance Tips:
- Lower `CONFIDENCE` if missing detections
- Increase `SUMMARY_INTERVAL` to reduce VLM calls
- Use GPU for faster processing

## 📝 How It Works

1. **Video Capture**: Connects to IP camera stream
2. **Detection**: YOLOv8 detects people in each frame
3. **Tracking**: Assigns unique IDs to track individuals
4. **Entry/Exit Logic**: Monitors when people enter/exit frame
5. **VLM Analysis**: Every 30s, Moondream analyzes the scene and provides natural language description

## 🧠 VLM (Vision Language Model)

The system uses **Moondream2**, a lightweight vision-language model that:
- Understands image content
- Generates natural language descriptions
- Provides context-aware scene analysis
- Runs locally (no API calls needed)

## 📸 Saved Frames

Event frames are automatically saved to `event_frames/` with timestamps:
- `summary_1234567890.jpg` - Frames captured during VLM analysis

## 🎯 Use Cases

- Monitor cafe entrance traffic
- Analyze busy/quiet periods
- Security monitoring
- Customer flow analysis
- Occupancy tracking

## 📄 License

Free to use for personal and commercial projects.

---

**Made with ❤️ for cafe monitoring**
