# ⚡ AI Distraction Detector — Quickstart Guide

Get up and running in under 2 minutes after cloning from GitHub!

---

## 📋 Prerequisites

- **Python 3.12+** ([Download Python](https://www.python.org/downloads/))
- **Webcam** (built-in or USB camera)
- **Git** ([Download Git](https://git-scm.com/))

---

## 🚀 5-Step Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/AI_Distraction_Detector.git
cd AI_Distraction_Detector
```

---

### 2. Create a Virtual Environment

#### 💻 Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### 🍎 macOS / 🐧 Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: YOLOv11 weights (`yolo11n.pt`) and MediaPipe face models are downloaded automatically on first launch!

---

### 4. Add Your Distraction Videos or Memes (Optional)

- **Videos**: Drop your `.mp4`, `.mov`, or `.avi` files into `assets/videos/`
  *(Videos play fullscreen with native audio when distraction is detected)*
- **Memes**: Drop `.jpg` or `.png` images into `assets/memes/` and sound files into `assets/audio/` *(Used as fallback if no videos are present)*

---

### 5. Launch the Detector!

#### 💻 Windows
```powershell
.\venv\Scripts\python.exe main.py
```

#### 🍎 macOS / 🐧 Linux
```bash
python main.py
```

---

## 🎮 Keyboard Controls

| Key | Action |
|:---:|:---|
| **`Q`** | Quit application |
| **`R`** | Reset distraction timers |
| **`F`** | Toggle preview window fullscreen |
| **`M`** | Mute / Unmute audio |

---

## ⚙️ Key Configuration Options

Modify [`config.py`](config.py) to customize behavior:

```python
PHONE_TRIGGER_DURATION = 3.0       # Trigger warning after 3s of continuous phone detection
HEAD_DOWN_TRIGGER_DURATION = 3.0   # Trigger warning after 3s looking down
COOLDOWN_DURATION = 30.0           # Ignore detections for 30s after a warning
DETECTION_THRESHOLD = 0.5          # YOLO object detection confidence threshold
```

---

## 🔧 Troubleshooting

| Issue | Solution |
|:---|:---|
| `ModuleNotFoundError: No module named 'ultralytics'` | Run `.\venv\Scripts\python.exe main.py` instead of global `python main.py` |
| **Camera not opening** | Ensure no other app (Zoom, Teams, Skype) is using your webcam |
| **GPU Acceleration** | To use NVIDIA GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
