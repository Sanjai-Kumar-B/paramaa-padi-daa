"""
AI Distraction Detector — Configuration Module

Centralizes all configurable parameters for the application.
Modify values here to tune detection sensitivity, timing, display, and more.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass
class Config:
    """
    Application-wide configuration.

    All tunable parameters are defined here as class attributes with sensible defaults.
    To customize, either modify the defaults below or create a Config instance with
    keyword arguments:
        config = Config(PHONE_TRIGGER_DURATION=5.0, COOLDOWN_DURATION=60.0)
    """

    # ── Paths ──────────────────────────────────────────────────────────────
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    YOLO_MODEL: str = "yolo11n.pt"
    MEMES_DIR: str = "assets/memes"
    AUDIO_DIR: str = "assets/audio"
    VIDEOS_DIR: str = "assets/videos"
    CSV_LOG_FILE: str = "stats/distraction_log.csv"
    SCREENSHOT_DIR: str = "stats/screenshots"


    # ── Detection ──────────────────────────────────────────────────────────
    DETECTION_THRESHOLD: float = 0.5          # YOLO confidence threshold
    PHONE_CLASS_ID: int = 67                  # COCO class ID for 'cell phone'
    PERSON_CLASS_ID: int = 0                  # COCO class ID for 'person'

    # ── Proximity / False-Positive Reduction ───────────────────────────────
    PHONE_FACE_DISTANCE_RATIO: float = 0.6   # Max normalized distance for phone-face proximity
    PHONE_MIN_AREA_RATIO: float = 0.005       # Min phone bbox area relative to frame (reject tiny)
    PHONE_MAX_Y_RATIO: float = 0.85           # Reject phones below this y-ratio (likely on table)
    PHONE_PERSON_IOU_THRESHOLD: float = 0.05  # Min IoU between phone and person bboxes

    # ── Timing ─────────────────────────────────────────────────────────────
    PHONE_TRIGGER_DURATION: float = 3.0       # Seconds of continuous phone detection to trigger
    HEAD_DOWN_TRIGGER_DURATION: float = 3.0   # Seconds of continuous head-down to trigger
    COOLDOWN_DURATION: float = 30.0           # Seconds to ignore detections after warning
    WARNING_DISPLAY_DURATION: float = 3.0     # Fallback display time if audio is muted (seconds)

    # ── Display ────────────────────────────────────────────────────────────
    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 720
    WINDOW_NAME: str = "AI Distraction Detector"
    OVERLAY_FONT_SCALE: float = 0.6
    OVERLAY_THICKNESS: int = 2
    OVERLAY_BG_ALPHA: float = 0.6             # Semi-transparent overlay background

    # ── Audio ──────────────────────────────────────────────────────────────
    AUDIO_VOLUME: float = 0.8                 # 0.0 – 1.0

    # ── Head Pose Thresholds (degrees) ─────────────────────────────────────
    HEAD_PITCH_DOWN: float = 15.0             # Pitch > this → looking down
    HEAD_PITCH_UP: float = -25.0              # Pitch < this → looking up
    HEAD_YAW_LEFT: float = 25.0               # Yaw > this → looking left
    HEAD_YAW_RIGHT: float = -25.0             # Yaw < this → looking right

    # ── Colors (BGR for OpenCV) ────────────────────────────────────────────
    COLOR_PERSON: Tuple[int, int, int] = (0, 255, 0)       # Green
    COLOR_PHONE: Tuple[int, int, int] = (0, 0, 255)        # Red
    COLOR_FACE: Tuple[int, int, int] = (255, 200, 0)       # Cyan-ish
    COLOR_WARNING: Tuple[int, int, int] = (0, 0, 255)      # Red
    COLOR_INFO: Tuple[int, int, int] = (255, 255, 255)     # White
    COLOR_COOLDOWN: Tuple[int, int, int] = (0, 165, 255)   # Orange
    COLOR_TIMER: Tuple[int, int, int] = (0, 255, 255)      # Yellow

    # ── Derived Paths (resolved at runtime) ────────────────────────────────
    @property
    def memes_path(self) -> Path:
        """Absolute path to the memes directory."""
        return self.BASE_DIR / self.MEMES_DIR

    @property
    def audio_path(self) -> Path:
        """Absolute path to the audio directory."""
        return self.BASE_DIR / self.AUDIO_DIR

    @property
    def videos_path(self) -> Path:
        """Absolute path to the videos directory."""
        return self.BASE_DIR / self.VIDEOS_DIR

    @property
    def csv_log_path(self) -> Path:
        """Absolute path to the CSV log file."""
        return self.BASE_DIR / self.CSV_LOG_FILE

    @property
    def screenshot_path(self) -> Path:
        """Absolute path to the screenshots directory."""
        return self.BASE_DIR / self.SCREENSHOT_DIR

    @property
    def model_path(self) -> str:
        """YOLO model path (can be relative — Ultralytics handles download)."""
        return self.YOLO_MODEL
