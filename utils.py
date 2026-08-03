"""
AI Distraction Detector — Utilities Module

Provides helper classes and functions:
- FPSCounter: Rolling average FPS measurement.
- StatisticsTracker: Tracks focus time, distraction count, phone usage time.
- CSVLogger: Logs distraction events to a CSV file.
- OverlayRenderer: Draws the info overlay panel on frames.
- save_screenshot: Saves timestamped screenshots.
"""

import csv
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config import Config

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# FPS Counter
# ─────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Measures frames per second with a rolling average.

    Uses time.perf_counter() for high-precision timing.
    Maintains a rolling window of frame timestamps for smooth FPS display.
    """

    def __init__(self, window_size: int = 30) -> None:
        """
        Args:
            window_size: Number of frames for rolling average.
        """
        self._window_size = window_size
        self._timestamps: list[float] = []
        self._fps: float = 0.0

    def tick(self) -> float:
        """
        Record a new frame and compute FPS.

        Returns:
            Current FPS value.
        """
        now = time.perf_counter()
        self._timestamps.append(now)

        # Keep only the last N timestamps
        if len(self._timestamps) > self._window_size:
            self._timestamps = self._timestamps[-self._window_size:]

        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 0:
                self._fps = (len(self._timestamps) - 1) / elapsed

        return self._fps

    @property
    def fps(self) -> float:
        """Current FPS value."""
        return self._fps


# ─────────────────────────────────────────────────────────────────────────────
# Statistics Tracker
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DailyStats:
    """Daily aggregated statistics."""

    date: str = ""
    total_focus_time: float = 0.0      # Seconds
    total_distraction_count: int = 0
    total_phone_usage_time: float = 0.0  # Seconds
    total_head_down_time: float = 0.0    # Seconds
    session_start: float = 0.0


class StatisticsTracker:
    """
    Tracks real-time and daily distraction statistics.

    Maintains counters for focus time, distraction events,
    and phone usage duration. All times are in seconds.
    """

    def __init__(self) -> None:
        self.session_start: float = time.time()

        # Counters
        self.distraction_count: int = 0
        self.phone_usage_time: float = 0.0
        self.head_down_time: float = 0.0

        # Phone tracking
        self._phone_start_time: Optional[float] = None
        self._head_down_start_time: Optional[float] = None

        # Daily stats
        self.daily_stats = DailyStats(
            date=datetime.now().strftime("%Y-%m-%d"),
            session_start=self.session_start,
        )

        logger.info("Statistics tracker initialized")

    @property
    def focus_time(self) -> float:
        """Total focus time = session time - distraction time."""
        elapsed = time.time() - self.session_start
        return max(0.0, elapsed - self.phone_usage_time - self.head_down_time)

    @property
    def session_duration(self) -> float:
        """Total session duration in seconds."""
        return time.time() - self.session_start

    def start_phone_usage(self) -> None:
        """Mark the start of phone usage."""
        if self._phone_start_time is None:
            self._phone_start_time = time.time()

    def stop_phone_usage(self) -> None:
        """Mark the end of phone usage and accumulate time."""
        if self._phone_start_time is not None:
            duration = time.time() - self._phone_start_time
            self.phone_usage_time += duration
            self._phone_start_time = None

    def start_head_down(self) -> None:
        """Mark the start of head-down looking."""
        if self._head_down_start_time is None:
            self._head_down_start_time = time.time()

    def stop_head_down(self) -> None:
        """Mark the end of head-down looking and accumulate time."""
        if self._head_down_start_time is not None:
            duration = time.time() - self._head_down_start_time
            self.head_down_time += duration
            self._head_down_start_time = None

    def record_distraction(self) -> None:
        """Record a distraction event."""
        self.distraction_count += 1
        self.daily_stats.total_distraction_count += 1
        logger.info(f"Distraction #{self.distraction_count} recorded")

    def get_summary(self) -> dict:
        """
        Get a summary dictionary of current statistics.

        Returns:
            Dictionary with all stats formatted for display.
        """
        return {
            "session_duration": self._format_time(self.session_duration),
            "focus_time": self._format_time(self.focus_time),
            "distraction_count": self.distraction_count,
            "phone_usage_time": self._format_time(self.phone_usage_time),
            "head_down_time": self._format_time(self.head_down_time),
        }

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds into HH:MM:SS string."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"


# ─────────────────────────────────────────────────────────────────────────────
# CSV Logger
# ─────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    """
    Logs distraction events to a CSV file.

    Creates the file with headers on first write if it doesn't exist.
    Appends each event as a new row.
    """

    HEADERS = [
        "timestamp",
        "event_type",
        "duration_seconds",
        "confidence",
        "details",
    ]

    def __init__(self, csv_path: Path) -> None:
        """
        Args:
            csv_path: Path to the CSV log file.
        """
        self.csv_path = csv_path
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create the CSV file with headers if it doesn't exist."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self.HEADERS)
            logger.info(f"Created CSV log: {self.csv_path}")

    def log_event(
        self,
        event_type: str,
        duration: float = 0.0,
        confidence: float = 0.0,
        details: str = "",
    ) -> None:
        """
        Log a distraction event.

        Args:
            event_type: Type of event (e.g., "phone_detected", "head_down", "warning_triggered").
            duration: Duration of the event in seconds.
            confidence: Detection confidence score.
            details: Additional details or context.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, event_type, f"{duration:.2f}", f"{confidence:.2f}", details])
        except Exception as e:
            logger.error(f"Failed to write CSV log: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Screenshot Utility
# ─────────────────────────────────────────────────────────────────────────────

def save_screenshot(frame: np.ndarray, directory: Path) -> Optional[Path]:
    """
    Save a timestamped screenshot.

    Args:
        frame: BGR image to save.
        directory: Directory to save the screenshot in.

    Returns:
        Path to the saved screenshot, or None on failure.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"distraction_{timestamp}.png"
        filepath = directory / filename
        cv2.imwrite(str(filepath), frame)
        logger.info(f"Screenshot saved: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save screenshot: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Overlay Renderer
# ─────────────────────────────────────────────────────────────────────────────

class OverlayRenderer:
    """
    Draws the information overlay panel on the video frame.

    Displays:
    - FPS
    - Phone detection status
    - Face detection status
    - Head direction
    - Timer progress
    - Cooldown countdown
    - Detection confidence
    - Statistics summary
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = config.OVERLAY_FONT_SCALE
        self.thickness = config.OVERLAY_THICKNESS

    def draw(
        self,
        frame: np.ndarray,
        fps: float,
        phone_detected: bool,
        face_detected: bool,
        head_direction: str,
        phone_timer: float,
        head_timer: float,
        cooldown_remaining: float,
        phone_confidence: float,
        is_muted: bool,
        stats: dict,
    ) -> np.ndarray:
        """
        Draw the complete overlay panel on the frame.

        Args:
            frame: BGR image to draw on.
            fps: Current FPS.
            phone_detected: Whether a valid phone is detected.
            face_detected: Whether a face is detected.
            head_direction: Current head direction string.
            phone_timer: Seconds of continuous phone detection.
            head_timer: Seconds of continuous head-down detection.
            cooldown_remaining: Seconds remaining in cooldown.
            phone_confidence: Highest phone detection confidence.
            is_muted: Whether audio is muted.
            stats: Statistics dictionary from StatisticsTracker.

        Returns:
            Annotated frame.
        """
        h, w = frame.shape[:2]

        # ── Semi-transparent background panel ──
        panel_w = 320
        panel_h = 380
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, self.config.OVERLAY_BG_ALPHA, frame, 1 - self.config.OVERLAY_BG_ALPHA, 0, frame)

        # ── Draw info lines ──
        x, y = 20, 35
        line_height = 28

        # FPS
        self._draw_line(frame, f"FPS: {fps:.1f}", x, y, self.config.COLOR_INFO)
        y += line_height

        # Phone Detection
        phone_color = self.config.COLOR_WARNING if phone_detected else (0, 200, 0)
        phone_status = "YES" if phone_detected else "No"
        self._draw_line(frame, f"Phone: {phone_status}", x, y, phone_color)
        if phone_detected:
            self._draw_line(frame, f" ({phone_confidence:.0%})", x + 140, y, phone_color)
        y += line_height

        # Face Detection
        face_color = (0, 200, 0) if face_detected else (100, 100, 100)
        face_status = "YES" if face_detected else "No"
        self._draw_line(frame, f"Face: {face_status}", x, y, face_color)
        y += line_height

        # Head Direction
        head_color = self.config.COLOR_WARNING if head_direction == "Looking Down" else self.config.COLOR_INFO
        self._draw_line(frame, f"Head: {head_direction}", x, y, head_color)
        y += line_height

        # Phone Timer
        if phone_timer > 0:
            timer_color = self.config.COLOR_WARNING if phone_timer > 1.5 else self.config.COLOR_TIMER
            self._draw_line(frame, f"Phone Timer: {phone_timer:.1f}s / {self.config.PHONE_TRIGGER_DURATION:.0f}s", x, y, timer_color)
            # Progress bar
            progress = min(1.0, phone_timer / self.config.PHONE_TRIGGER_DURATION)
            bar_x = x
            bar_y = y + 5
            bar_w = 280
            bar_h = 8
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), timer_color, -1)
            y += line_height + 10
        else:
            y += line_height

        # Head Timer
        if head_timer > 0:
            timer_color = self.config.COLOR_WARNING if head_timer > 1.5 else self.config.COLOR_TIMER
            self._draw_line(frame, f"Head Timer: {head_timer:.1f}s / {self.config.HEAD_DOWN_TRIGGER_DURATION:.0f}s", x, y, timer_color)
            progress = min(1.0, head_timer / self.config.HEAD_DOWN_TRIGGER_DURATION)
            bar_x = x
            bar_y = y + 5
            bar_w = 280
            bar_h = 8
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), timer_color, -1)
            y += line_height + 10
        else:
            y += line_height

        # Cooldown
        if cooldown_remaining > 0:
            self._draw_line(
                frame,
                f"COOLDOWN: {cooldown_remaining:.0f}s",
                x, y,
                self.config.COLOR_COOLDOWN,
            )
            y += line_height
        else:
            y += line_height

        # Mute status
        if is_muted:
            self._draw_line(frame, "MUTED", x, y, (0, 0, 200))
        y += line_height

        # ── Statistics panel (bottom-left) ──
        stats_y = h - 160
        stats_x = 20
        stats_panel_w = 280
        stats_panel_h = 150

        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (10, stats_y - 10), (10 + stats_panel_w, stats_y + stats_panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay2, self.config.OVERLAY_BG_ALPHA, frame, 1 - self.config.OVERLAY_BG_ALPHA, 0, frame)

        self._draw_line(frame, "── Statistics ──", stats_x, stats_y + 5, (200, 200, 200))
        stats_y += line_height
        self._draw_line(frame, f"Session: {stats.get('session_duration', '00:00')}", stats_x, stats_y, self.config.COLOR_INFO)
        stats_y += line_height
        self._draw_line(frame, f"Focus: {stats.get('focus_time', '00:00')}", stats_x, stats_y, (0, 200, 0))
        stats_y += line_height
        self._draw_line(frame, f"Distractions: {stats.get('distraction_count', 0)}", stats_x, stats_y, self.config.COLOR_WARNING)
        stats_y += line_height
        self._draw_line(frame, f"Phone Time: {stats.get('phone_usage_time', '00:00')}", stats_x, stats_y, (0, 165, 255))

        # ── Keyboard shortcuts (bottom-right) ──
        shortcuts_x = w - 240
        shortcuts_y = h - 120
        shortcuts = ["Q: Quit", "R: Reset", "F: Fullscreen", "M: Mute"]

        overlay3 = frame.copy()
        cv2.rectangle(overlay3, (shortcuts_x - 10, shortcuts_y - 20), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay3, self.config.OVERLAY_BG_ALPHA, frame, 1 - self.config.OVERLAY_BG_ALPHA, 0, frame)

        for shortcut in shortcuts:
            self._draw_line(frame, shortcut, shortcuts_x, shortcuts_y, (180, 180, 180))
            shortcuts_y += 24

        return frame

    def _draw_line(
        self,
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw a single line of text with optional shadow for readability."""
        # Shadow
        cv2.putText(frame, text, (x + 1, y + 1), self.font, self.font_scale, (0, 0, 0), self.thickness + 1, cv2.LINE_AA)
        # Main text
        cv2.putText(frame, text, (x, y), self.font, self.font_scale, color, self.thickness, cv2.LINE_AA)
