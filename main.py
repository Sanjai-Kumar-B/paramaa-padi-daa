"""
AI Distraction Detector — Main Application Module

Orchestrates the complete detection pipeline:
1. Captures webcam frames
2. Runs YOLO object detection (person + phone)
3. Runs MediaPipe face detection
4. Estimates head pose
5. Checks phone proximity and head direction
6. Manages distraction timers
7. Triggers warnings when thresholds are exceeded
8. Displays overlay information
9. Handles keyboard input

Usage:
    python main.py
"""

import logging
import sys
import time
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from config import Config
from detector import ObjectDetector, Detection
from face import FaceDetector, FaceData
from head_pose import HeadPoseEstimator, HeadDirection, HeadPose
from warning import WarningSystem
from utils import (
    FPSCounter,
    StatisticsTracker,
    CSVLogger,
    OverlayRenderer,
    save_screenshot,
)

# ─────────────────────────────────────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging() -> None:
    """Configure application logging with console and file handlers."""
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_format = "%H:%M:%S"

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))

    # File handler
    file_handler = logging.FileHandler("distraction_detector.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Application States
# ─────────────────────────────────────────────────────────────────────────────

class AppState(Enum):
    """Application state machine states."""

    MONITORING = "monitoring"
    WARNING = "warning"
    COOLDOWN = "cooldown"


# ─────────────────────────────────────────────────────────────────────────────
# Main Application Class
# ─────────────────────────────────────────────────────────────────────────────

class DistractionDetector:
    """
    Main orchestrator for the AI Distraction Detector.

    Manages the webcam capture loop, coordinates all detection modules,
    handles state transitions, and renders the UI overlay.

    State Machine:
        MONITORING → (timer >= threshold) → WARNING → (audio done) → COOLDOWN → (30s) → MONITORING

    Attributes:
        config: Application configuration.
        state: Current application state.
        is_fullscreen: Whether the preview window is fullscreen.
    """

    def __init__(self, config: Optional[Config] = None) -> None:
        """
        Initialize all detector modules and system components.

        Args:
            config: Application configuration. Uses defaults if None.
        """
        self.config = config or Config()
        self.state = AppState.MONITORING
        self.is_fullscreen = False

        # ── Initialize modules ──
        logger.info("=" * 60)
        logger.info("AI Distraction Detector — Initializing")
        logger.info("=" * 60)

        self.object_detector = ObjectDetector(self.config)
        self.face_detector = FaceDetector(self.config)
        self.head_pose_estimator = HeadPoseEstimator(self.config)
        self.warning_system = WarningSystem(self.config)
        self.fps_counter = FPSCounter()
        self.stats = StatisticsTracker()
        self.csv_logger = CSVLogger(self.config.csv_log_path)
        self.overlay = OverlayRenderer(self.config)

        # ── Timers ──
        self._phone_timer_start: Optional[float] = None
        self._head_down_timer_start: Optional[float] = None
        self._cooldown_start: Optional[float] = None

        # ── Detection state ──
        self._phone_detected: bool = False
        self._phone_confidence: float = 0.0
        self._face_detected: bool = False
        self._head_direction: str = HeadDirection.UNKNOWN.value

        # ── Webcam ──
        self._cap: Optional[cv2.VideoCapture] = None

        logger.info("All modules initialized successfully")
        logger.info("=" * 60)

    def run(self) -> None:
        """
        Main application loop.

        Opens the webcam, processes frames, and handles user input
        until the user quits or an error occurs.
        """
        try:
            self._open_camera()
            self._create_window()
            logger.info("Starting main detection loop... Press 'Q' to quit.")

            while True:
                # ── Capture frame ──
                ret, frame = self._cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera")
                    break

                # Resize frame to configured dimensions
                frame = cv2.resize(
                    frame,
                    (self.config.WINDOW_WIDTH, self.config.WINDOW_HEIGHT),
                )

                # ── Update FPS ──
                fps = self.fps_counter.tick()

                # ── Process based on state ──
                if self.state == AppState.MONITORING:
                    frame = self._process_monitoring(frame)
                elif self.state == AppState.COOLDOWN:
                    frame = self._process_cooldown(frame)
                # WARNING state is handled synchronously in _trigger_warning

                # ── Draw overlay ──
                phone_timer = self._get_phone_timer()
                head_timer = self._get_head_down_timer()
                cooldown_remaining = self._get_cooldown_remaining()

                frame = self.overlay.draw(
                    frame=frame,
                    fps=fps,
                    phone_detected=self._phone_detected,
                    face_detected=self._face_detected,
                    head_direction=self._head_direction,
                    phone_timer=phone_timer,
                    head_timer=head_timer,
                    cooldown_remaining=cooldown_remaining,
                    phone_confidence=self._phone_confidence,
                    is_muted=self.warning_system.is_muted,
                    stats=self.stats.get_summary(),
                )

                # ── Display ──
                cv2.imshow(self.config.WINDOW_NAME, frame)

                # ── Handle keyboard input ──
                if self._handle_keyboard():
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C)")
        except Exception as e:
            logger.exception(f"Fatal error: {e}")
        finally:
            self._cleanup()

    def _process_monitoring(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame in MONITORING state.

        Runs detection pipeline and updates timers.

        Args:
            frame: Current BGR frame.

        Returns:
            Annotated frame.
        """
        # ── Step 1: Object Detection (YOLO) ──
        detections = self.object_detector.detect(frame)
        persons = self.object_detector.get_persons(detections)
        phones = self.object_detector.get_phones(detections)

        # ── Step 2: Face Detection (MediaPipe) ──
        face_data = self.face_detector.detect(frame)
        self._face_detected = face_data.detected

        # ── Step 3: Head Pose Estimation ──
        head_pose = HeadPose()
        if face_data.detected:
            landmarks_2d = self.face_detector.get_pose_landmarks_2d(face_data)
            if landmarks_2d is not None:
                head_pose = self.head_pose_estimator.estimate(
                    landmarks_2d, frame.shape
                )
                self._head_direction = head_pose.direction_str
            else:
                self._head_direction = HeadDirection.UNKNOWN.value
        else:
            self._head_direction = HeadDirection.UNKNOWN.value

        # ── Step 4: Filter false-positive phones ──
        valid_phones = self.object_detector.filter_false_positives(
            phones=phones,
            persons=persons,
            face_bbox=face_data.bbox,
            frame_shape=frame.shape,
        )

        self._phone_detected = len(valid_phones) > 0
        self._phone_confidence = max(
            (p.confidence for p in valid_phones), default=0.0
        )

        # ── Step 5: Draw detections ──
        frame = self.object_detector.draw_detections(frame, detections, valid_phones)
        frame = self.face_detector.draw_landmarks(frame, face_data)
        if face_data.detected and head_pose.direction != HeadDirection.UNKNOWN:
            frame = self.head_pose_estimator.draw_pose(
                frame, head_pose, face_data.landmarks.nose_tip
            )

        # ── Step 6: Update phone timer ──
        if self._phone_detected and len(persons) > 0:
            if self._phone_timer_start is None:
                self._phone_timer_start = time.time()
                self.stats.start_phone_usage()
            phone_elapsed = time.time() - self._phone_timer_start
            if phone_elapsed >= self.config.PHONE_TRIGGER_DURATION:
                logger.info(f"Phone detected for {phone_elapsed:.1f}s — triggering warning!")
                self.csv_logger.log_event(
                    "phone_distraction",
                    duration=phone_elapsed,
                    confidence=self._phone_confidence,
                    details="Phone detected near user",
                )
                self.stats.stop_phone_usage()
                self._trigger_warning(frame)
                return frame
        else:
            if self._phone_timer_start is not None:
                self.stats.stop_phone_usage()
            self._phone_timer_start = None

        # ── Step 7: Update head-down timer ──
        if head_pose.direction == HeadDirection.DOWN:
            if self._head_down_timer_start is None:
                self._head_down_timer_start = time.time()
                self.stats.start_head_down()
            head_elapsed = time.time() - self._head_down_timer_start
            if head_elapsed >= self.config.HEAD_DOWN_TRIGGER_DURATION:
                logger.info(f"Head down for {head_elapsed:.1f}s — triggering warning!")
                self.csv_logger.log_event(
                    "head_down_distraction",
                    duration=head_elapsed,
                    confidence=head_pose.confidence,
                    details=f"Head direction: {head_pose.direction_str}",
                )
                self.stats.stop_head_down()
                self._trigger_warning(frame)
                return frame
        else:
            if self._head_down_timer_start is not None:
                self.stats.stop_head_down()
            self._head_down_timer_start = None

        return frame

    def _process_cooldown(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame in COOLDOWN state.

        Still runs detection for display but doesn't trigger warnings.
        Transitions to MONITORING when cooldown expires.

        Args:
            frame: Current BGR frame.

        Returns:
            Annotated frame.
        """
        # Still run detection for visual feedback
        detections = self.object_detector.detect(frame)
        persons = self.object_detector.get_persons(detections)
        phones = self.object_detector.get_phones(detections)

        face_data = self.face_detector.detect(frame)
        self._face_detected = face_data.detected

        if face_data.detected:
            landmarks_2d = self.face_detector.get_pose_landmarks_2d(face_data)
            if landmarks_2d is not None:
                head_pose = self.head_pose_estimator.estimate(
                    landmarks_2d, frame.shape
                )
                self._head_direction = head_pose.direction_str
                frame = self.head_pose_estimator.draw_pose(
                    frame, head_pose, face_data.landmarks.nose_tip
                )

        valid_phones = self.object_detector.filter_false_positives(
            phones, persons, face_data.bbox, frame.shape
        )
        self._phone_detected = len(valid_phones) > 0
        self._phone_confidence = max(
            (p.confidence for p in valid_phones), default=0.0
        )

        frame = self.object_detector.draw_detections(frame, detections, valid_phones)
        frame = self.face_detector.draw_landmarks(frame, face_data)

        # Draw cooldown banner
        remaining = self._get_cooldown_remaining()
        if remaining <= 0:
            self.state = AppState.MONITORING
            self._cooldown_start = None
            logger.info("Cooldown expired — resuming monitoring")
        else:
            # Large cooldown text in center
            text = f"COOLDOWN: {remaining:.0f}s"
            font = cv2.FONT_HERSHEY_DUPLEX
            text_size = cv2.getTextSize(text, font, 1.5, 2)[0]
            tx = (frame.shape[1] - text_size[0]) // 2
            ty = 50
            cv2.putText(frame, text, (tx + 2, ty + 2), font, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (tx, ty), font, 1.5, self.config.COLOR_COOLDOWN, 2, cv2.LINE_AA)

        return frame

    def _trigger_warning(self, frame: np.ndarray) -> None:
        """
        Transition to WARNING state and execute the warning sequence.

        Args:
            frame: Current frame (for screenshot).
        """
        self.state = AppState.WARNING
        self.stats.record_distraction()

        # Save screenshot
        save_screenshot(frame, self.config.screenshot_path)

        # Execute warning (blocks until complete)
        self.warning_system.trigger_warning()

        # Transition to cooldown
        self._phone_timer_start = None
        self._head_down_timer_start = None
        self._cooldown_start = time.time()
        self.state = AppState.COOLDOWN
        logger.info(f"Entering cooldown ({self.config.COOLDOWN_DURATION}s)")

    def _handle_keyboard(self) -> bool:
        """
        Process keyboard input.

        Returns:
            True if the application should quit.
        """
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            logger.info("Quit requested")
            return True

        elif key == ord("r") or key == ord("R"):
            self._reset_timers()
            logger.info("Timers reset by user")

        elif key == ord("f") or key == ord("F"):
            self._toggle_fullscreen()

        elif key == ord("m") or key == ord("M"):
            muted = self.warning_system.toggle_mute()
            logger.info(f"Audio {'muted' if muted else 'unmuted'}")

        return False

    def _reset_timers(self) -> None:
        """Reset all detection timers."""
        if self._phone_timer_start is not None:
            self.stats.stop_phone_usage()
        if self._head_down_timer_start is not None:
            self.stats.stop_head_down()
        self._phone_timer_start = None
        self._head_down_timer_start = None
        self._phone_detected = False

    def _toggle_fullscreen(self) -> None:
        """Toggle the preview window between fullscreen and windowed."""
        self.is_fullscreen = not self.is_fullscreen
        if self.is_fullscreen:
            cv2.setWindowProperty(
                self.config.WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
        else:
            cv2.setWindowProperty(
                self.config.WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL,
            )
        logger.info(f"Fullscreen: {self.is_fullscreen}")

    def _get_phone_timer(self) -> float:
        """Get elapsed time of continuous phone detection."""
        if self._phone_timer_start is None:
            return 0.0
        return time.time() - self._phone_timer_start

    def _get_head_down_timer(self) -> float:
        """Get elapsed time of continuous head-down detection."""
        if self._head_down_timer_start is None:
            return 0.0
        return time.time() - self._head_down_timer_start

    def _get_cooldown_remaining(self) -> float:
        """Get remaining cooldown time in seconds."""
        if self._cooldown_start is None:
            return 0.0
        elapsed = time.time() - self._cooldown_start
        remaining = self.config.COOLDOWN_DURATION - elapsed
        return max(0.0, remaining)

    def _open_camera(self) -> None:
        """Open the default webcam."""
        logger.info("Opening webcam...")
        self._cap = cv2.VideoCapture(0)

        if not self._cap.isOpened():
            raise RuntimeError(
                "Could not open webcam. Check camera permissions and connections."
            )

        # Set camera properties for optimal performance
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.WINDOW_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.WINDOW_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        logger.info(f"Camera opened: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS")

    def _create_window(self) -> None:
        """Create the preview window."""
        cv2.namedWindow(self.config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self.config.WINDOW_NAME,
            self.config.WINDOW_WIDTH,
            self.config.WINDOW_HEIGHT,
        )

    def _cleanup(self) -> None:
        """Release all resources."""
        logger.info("Cleaning up resources...")

        # Stop stats tracking
        self.stats.stop_phone_usage()
        self.stats.stop_head_down()

        # Log final session stats
        summary = self.stats.get_summary()
        self.csv_logger.log_event(
            "session_end",
            duration=self.stats.session_duration,
            details=f"Focus: {summary['focus_time']}, "
                    f"Distractions: {summary['distraction_count']}, "
                    f"Phone: {summary['phone_usage_time']}",
        )

        # Release camera
        if self._cap is not None:
            self._cap.release()
            logger.info("Camera released")

        # Close modules
        self.face_detector.close()
        self.warning_system.cleanup()

        # Close all OpenCV windows
        cv2.destroyAllWindows()

        # Print session summary
        logger.info("=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info(f"  Duration:      {summary['session_duration']}")
        logger.info(f"  Focus Time:    {summary['focus_time']}")
        logger.info(f"  Distractions:  {summary['distraction_count']}")
        logger.info(f"  Phone Time:    {summary['phone_usage_time']}")
        logger.info(f"  Head Down:     {summary['head_down_time']}")
        logger.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Application entry point."""
    setup_logging()

    logger.info("Starting AI Distraction Detector...")

    # Create configuration (modify defaults here or use CLI args in the future)
    config = Config()

    # Create and run the detector
    app = DistractionDetector(config)
    app.run()


if __name__ == "__main__":
    main()
