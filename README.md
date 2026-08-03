# 🚀 AI Distraction Detector

A production-quality Python application that monitors your webcam in real-time, detects phone usage and head-down posture, and triggers full-screen meme warnings with audio to keep you focused.

---

## ✨ Features

| Feature | Description |
|---|---|
| **📸 Real-time Webcam Monitoring** | Continuous frame processing with live preview |
| **🤖 YOLOv11 Object Detection** | Detects persons and cell phones with bounding boxes |
| **😀 MediaPipe Face Mesh** | 478 facial landmarks including iris tracking |
| **🔄 Head Pose Estimation** | PnP-based direction detection (monitor/left/right/up/down) |
| **📱 Smart Phone Detection** | False-positive reduction — ignores phones on tables, far away, etc. |
| **⚠️ Warning System** | Plays fullscreen looping videos (or memes + audio) when distracted |
| **⏱️ Configurable Timers** | 3s trigger duration, 30s cooldown (all configurable) |
| **📊 Statistics Tracking** | Focus time, distraction count, phone usage time |
| **📝 CSV Logging** | Timestamped event log for analysis |
| **📸 Auto Screenshots** | Captures the moment of distraction |
| **🎮 Keyboard Controls** | Quit, reset, fullscreen, mute |

---

## 🗂️ Project Structure

```
AI_Distraction_Detector/
├── main.py              # Entry point — main detection loop
├── detector.py          # YOLO-based person + phone detection
├── face.py              # MediaPipe Face Mesh detection
├── head_pose.py         # Head pose estimation (pitch/yaw/roll)
├── warning.py           # Fullscreen video/meme display + audio playback
├── utils.py             # FPS, statistics, CSV logging, overlay
├── config.py            # All configurable parameters
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── assets/
│   ├── videos/          # Video warnings (.mp4, .avi, .mov, .mkv, .webm)
│   ├── memes/           # Meme images (.jpg, .png, .jpeg, .gif, .webp)
│   │   ├── meme1.jpg
│   │   └── meme2.jpg
│   └── audio/           # Audio clips (.mp3, .wav, .ogg)
│       ├── sound1.wav
│       └── sound2.wav
└── stats/               # Auto-generated

    ├── distraction_log.csv
    └── screenshots/
```

---

## 📦 Installation

### Prerequisites

- **Python 3.12+** — [Download](https://www.python.org/downloads/)
- **Webcam** — Built-in or USB camera
- **pip** — Python package manager (included with Python)

### Step 1: Clone or Download

```bash
cd AI_Distraction_Detector
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: YOLO Weights

The YOLO model weights (`yolo11n.pt`) are **downloaded automatically** on first run by the Ultralytics library. No manual download required.

### Step 5 (Optional): GPU Support

For NVIDIA GPU acceleration, install PyTorch with CUDA support:

```bash
# CUDA 12.1 (recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

The application automatically detects CUDA and uses GPU if available, otherwise falls back to CPU.

---

## 🚀 Running the Application

```bash
python main.py
```

A window will open showing your webcam feed with detection overlays.

---

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `R` | Reset all detection timers |
| `F` | Toggle fullscreen preview |
| `M` | Toggle audio mute |

---

## ⚙️ Configuration

All parameters are in [`config.py`](config.py). Key settings:

| Parameter | Default | Description |
|---|---|---|
| `DETECTION_THRESHOLD` | `0.5` | YOLO confidence threshold (0.0–1.0) |
| `PHONE_TRIGGER_DURATION` | `3.0` | Seconds of phone detection before warning |
| `HEAD_DOWN_TRIGGER_DURATION` | `3.0` | Seconds of head-down before warning |
| `COOLDOWN_DURATION` | `30.0` | Post-warning ignore period (seconds) |
| `WINDOW_WIDTH` | `1280` | Preview window width |
| `WINDOW_HEIGHT` | `720` | Preview window height |
| `YOLO_MODEL` | `"yolo11n.pt"` | YOLO model (nano/small/medium/large) |
| `AUDIO_VOLUME` | `0.8` | Volume level (0.0–1.0) |
| `PHONE_FACE_DISTANCE_RATIO` | `0.6` | Max phone-to-face distance ratio |
| `PHONE_MAX_Y_RATIO` | `0.85` | Reject phones below this y-ratio (table) |

### Head Pose Thresholds

| Parameter | Default | Description |
|---|---|---|
| `HEAD_PITCH_DOWN` | `15.0°` | Pitch above this = looking down |
| `HEAD_PITCH_UP` | `-25.0°` | Pitch below this = looking up |
| `HEAD_YAW_LEFT` | `25.0°` | Yaw above this = looking left |
| `HEAD_YAW_RIGHT` | `-25.0°` | Yaw below this = looking right |

---

## 🎨 Customizing Assets

### Adding Videos (Recommended)

Drop video files into `assets/videos/`:
- Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`
- Whenever video files exist in `assets/videos/`, the application will pick a random video and play it in a fullscreen loop when distraction is detected!
- If an audio file in `assets/audio/` has the same filename as the video (e.g. `funny_video.mp4` and `funny_video.mp3`), it will be played alongside the video.

### Adding Memes (Image Fallback)

Drop image files into `assets/memes/`:
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`
- Used automatically when `assets/videos/` is empty.

### Adding Audio

Drop audio files into `assets/audio/`:
- Supported formats: `.mp3`, `.wav`, `.ogg`, `.flac`
- Played alongside images (or matched video sound).


---

## 📊 Statistics & Logging

### Real-time Overlay

The overlay panel shows:
- FPS counter
- Phone detection status with confidence
- Face detection status
- Head direction (Monitor/Left/Right/Up/Down)
- Timer progress bars
- Cooldown countdown
- Session statistics (focus time, distractions, phone time)

### CSV Log

Events are logged to `stats/distraction_log.csv`:

```csv
timestamp,event_type,duration_seconds,confidence,details
2024-01-15 14:23:45,phone_distraction,3.20,0.87,Phone detected near user
2024-01-15 14:25:12,head_down_distraction,3.50,0.92,Head direction: Looking Down
2024-01-15 15:00:00,session_end,3600.00,0.00,"Focus: 55:30, Distractions: 3, Phone: 02:15"
```

### Screenshots

Distraction screenshots are saved to `stats/screenshots/` with timestamps.

---

## 🔍 How Detection Works

### Phone Detection Logic

A warning triggers ONLY when ALL of these are true:
1. **Cell phone detected** by YOLO (confidence ≥ threshold)
2. **Person detected** in the same frame
3. **Phone is near the person** (overlapping bounding boxes or center inside person)
4. **Phone is near the face** (within distance ratio)
5. **Phone is NOT on the table** (not at bottom of frame)
6. **Phone is NOT too small** (not a distant/background phone)
7. **Detection persists for 3+ seconds** continuously

### Head Pose Detection

1. MediaPipe detects 478 facial landmarks
2. 6 key landmarks are extracted (nose, chin, eyes, mouth corners)
3. `cv2.solvePnP` estimates 3D head rotation
4. Euler angles (pitch, yaw, roll) classify direction
5. Looking down for 3+ seconds triggers warning

### False Positive Reduction

The system avoids false triggers by:
- Requiring phone + person co-detection
- Checking phone-to-person spatial proximity (IoU)
- Rejecting small/distant phone detections
- Rejecting phones at the bottom of frame (table)
- Requiring continuous detection (brief appearances are ignored)

---

## 🔧 Troubleshooting

### Camera Not Opening

```
RuntimeError: Could not open webcam
```
- Check that your webcam is connected and not in use by another app
- On Windows, check **Settings → Privacy → Camera** permissions
- Try a different camera index: modify `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

### YOLO Model Download Fails

- Ensure you have internet access on first run
- Or manually download: `pip install ultralytics && yolo predict model=yolo11n.pt`

### Low FPS

- Use a smaller YOLO model: change `YOLO_MODEL` to `"yolo11n.pt"` (nano)
- Reduce `WINDOW_WIDTH` and `WINDOW_HEIGHT`
- Install PyTorch with CUDA for GPU acceleration

### MediaPipe Error

```
ImportError: DLL load failed
```
- On Windows, install [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- Try: `pip install mediapipe --upgrade`

### No Audio

- Ensure `pygame` is installed: `pip install pygame`
- Check that audio files exist in `assets/audio/`
- Unmute with the `M` key

---

## 🏗️ Architecture

The application follows a modular, event-driven architecture:

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Webcam      │────▶│  main.py      │────▶│  detector.py     │
│  (OpenCV)    │     │  Orchestrator │     │  YOLO Detection  │
└─────────────┘     │               │     └──────────────────┘
                    │               │
                    │               │────▶┌──────────────────┐
                    │               │     │  face.py          │
                    │               │     │  Face Mesh        │
                    │               │     └────────┬─────────┘
                    │               │              │
                    │               │────▶┌────────▼─────────┐
                    │               │     │  head_pose.py     │
                    │               │     │  Pose Estimation  │
                    │               │     └──────────────────┘
                    │               │
                    │  Timer Logic  │────▶┌──────────────────┐
                    │  State Machine│     │  warning.py       │
                    │               │     │  Meme + Audio     │
                    │               │     └──────────────────┘
                    │               │
                    │               │────▶┌──────────────────┐
                    │               │     │  utils.py         │
                    │               │     │  FPS, Stats, CSV  │
                    └───────────────┘     └──────────────────┘
```

### State Machine

```
MONITORING ──(timer ≥ 3s)──▶ WARNING ──(audio done)──▶ COOLDOWN ──(30s)──▶ MONITORING
     ▲                                                                          │
     └──────────────────────────────────────────────────────────────────────────┘
```

---

## 🔮 Future Expansion

The architecture is designed to support:

- 👁️ **Eye Gaze Estimation** — Track exactly where the user is looking
- 🖐️ **Hand Tracking** — Detect phone-holding gestures
- 👥 **Multiple People** — Monitor a classroom or office
- 🎓 **Student Monitoring** — Track attention in online classes
- 📋 **Attendance** — Automatic check-in/check-out
- 🌐 **Web Dashboard** — Real-time monitoring via browser
- 🗄️ **Database** — PostgreSQL/SQLite for long-term storage
- 📱 **Mobile Notifications** — Push alerts via Firebase/Telegram

---

## 📄 License

This project is for educational and personal use. Feel free to modify and extend it.

---

## 🙏 Credits

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) — Object detection
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) — Face landmark detection
- [OpenCV](https://opencv.org/) — Computer vision & display
- [pygame](https://www.pygame.org/) — Audio playback
