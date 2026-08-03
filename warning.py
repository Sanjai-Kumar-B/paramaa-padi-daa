"""
AI Distraction Detector — Warning System Module

Handles the distraction warning workflow:
1. Plays video from assets/videos/ fullscreen with native embedded audio synchronized via ffpyplayer.
   Both video frames and audio stream are decoded from the same engine to guarantee 100% lip-sync.
2. Disables separate audio files when playing videos (plays video's own audio).
3. Image fallback: Selects random meme image from assets/memes/ + audio from assets/audio/ if no videos exist.
4. Displays warning fullscreen via OpenCV and returns control when complete.

Supports mute toggle and graceful fallback if no assets are found.
"""

import logging
import os
import random
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

try:
    import pygame
except ImportError:
    raise ImportError(
        "pygame is required for audio playback. Install with: pip install pygame"
    )

from config import Config

logger = logging.getLogger(__name__)


class WarningSystem:
    """
    Manages the distraction warning display (videos, memes, and audio).

    Scans asset directories on init, randomly selects videos or memes/audio,
    and handles fullscreen playback with perfectly synchronized native video audio.

    Attributes:
        config: Application configuration.
        video_files: List of discovered video file paths.
        meme_files: List of discovered meme image paths.
        audio_files: List of discovered audio file paths.
        is_muted: Whether audio playback is suppressed.
    """

    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac"}

    def __init__(self, config: Config) -> None:
        """
        Initialize the warning system and scan asset directories.

        Args:
            config: Application configuration.
        """
        self.config = config
        self.is_muted: bool = False
        self._warning_window_name = "DISTRACTION WARNING"

        # Scan for assets
        self.video_files = self._scan_directory(config.videos_path, self.VIDEO_EXTENSIONS)
        self.meme_files = self._scan_directory(config.memes_path, self.IMAGE_EXTENSIONS)
        self.audio_files = self._scan_directory(config.audio_path, self.AUDIO_EXTENSIONS)

        logger.info(f"Found {len(self.video_files)} video(s) in {config.videos_path}")
        logger.info(f"Found {len(self.meme_files)} meme(s) in {config.memes_path}")
        logger.info(f"Found {len(self.audio_files)} audio file(s) in {config.audio_path}")

        # Initialize pygame mixer for audio fallback playback
        try:
            pygame.mixer.init()
            pygame.mixer.music.set_volume(config.AUDIO_VOLUME)
            logger.info("pygame mixer initialized")
        except Exception as e:
            logger.error(f"Failed to initialize pygame mixer: {e}")

    def _scan_directory(self, directory: Path, extensions: set) -> List[Path]:
        """Scan a directory for files with specific extensions."""
        if not directory.exists():
            logger.warning(f"Asset directory not found: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {directory}")
            return []

        files = [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ]
        files.sort()
        return files

    def trigger_warning(self) -> None:
        """
        Execute the warning sequence:
        1. If video files are present in assets/videos/, play a random video in loop fullscreen with native synced audio.
        2. Otherwise, fall back to image meme + separate audio display.
        """
        logger.info("⚠ DISTRACTION WARNING TRIGGERED!")

        # Rescan directories dynamically
        self.video_files = self._scan_directory(self.config.videos_path, self.VIDEO_EXTENSIONS)
        self.meme_files = self._scan_directory(self.config.memes_path, self.IMAGE_EXTENSIONS)
        self.audio_files = self._scan_directory(self.config.audio_path, self.AUDIO_EXTENSIONS)

        if self.video_files:
            video_path = random.choice(self.video_files)
            self._play_video_fullscreen(video_path)
        else:
            meme_image = self._select_random_meme()
            audio_file = self._select_random_audio()

            # Display fullscreen meme
            self._show_fullscreen_image(meme_image)

            # Play separate audio only for meme images
            if audio_file and not self.is_muted:
                self._play_audio(audio_file)
                self._wait_for_audio()
            else:
                time.sleep(self.config.WARNING_DISPLAY_DURATION)

            self._close_warning_display()

        logger.info("Warning sequence completed")

    def _play_video_fullscreen(self, video_path: Path) -> None:
        """
        Play a video file fullscreen in OpenCV with native embedded audio synchronized via ffpyplayer.
        Video frames and audio stream are tied to the same hardware audio clock for 100% lip-sync.

        Args:
            video_path: Path to the video file.
        """
        logger.info(f"Playing video with native synced audio: {video_path.name}")

        from ffpyplayer.player import MediaPlayer

        ff_opts = {'volume': self.config.AUDIO_VOLUME if not self.is_muted else 0.0}
        player = MediaPlayer(str(video_path), ff_opts=ff_opts)

        # Setup fullscreen window
        cv2.namedWindow(self._warning_window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            self._warning_window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )

        min_play_duration = 4.0
        start_time = time.time()
        loop_count = 0
        max_loops = 3

        try:
            while True:
                frame, val = player.get_frame()

                if val == 'eof':
                    loop_count += 1
                    elapsed = time.time() - start_time
                    if elapsed >= min_play_duration or loop_count >= max_loops:
                        break
                    # Seek to start for looping
                    player.seek(0, relative=False)
                    continue

                if val == 'paused':
                    time.sleep(0.01)
                    continue

                if frame is not None:
                    img, t = frame
                    if img is not None:
                        w, h = img.get_size()
                        arr = np.uint8(img.to_bytearray()[0]).reshape((h, w, 3))
                        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                        cv2.imshow(self._warning_window_name, bgr)

                # Sleep exact presentation timestamp delay to maintain 100% sync with audio clock
                if isinstance(val, (int, float)) and val > 0:
                    time.sleep(val)
                else:
                    time.sleep(0.001)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    logger.info("Video warning stopped by keypress")
                    break

        except Exception as e:
            logger.error(f"Error during video playback: {e}")
        finally:
            player.close_player()
            self._close_warning_display()

    def _select_random_meme(self) -> Optional[np.ndarray]:
        """Randomly select and load a meme image."""
        if not self.meme_files:
            logger.warning("No meme files found, generating fallback image")
            return self._generate_fallback_image()

        meme_path = random.choice(self.meme_files)
        logger.info(f"Selected meme: {meme_path.name}")

        image = cv2.imread(str(meme_path))
        if image is None:
            logger.error(f"Failed to load image: {meme_path}")
            return self._generate_fallback_image()

        return image

    def _select_random_audio(self) -> Optional[Path]:
        """Randomly select an audio file (for fallback meme images)."""
        if not self.audio_files:
            logger.warning("No audio files found")
            return None

        audio_path = random.choice(self.audio_files)
        logger.info(f"Selected audio: {audio_path.name}")
        return audio_path

    def _show_fullscreen_image(self, image: Optional[np.ndarray]) -> None:
        """Display an image in a fullscreen OpenCV window."""
        if image is None:
            image = self._generate_fallback_image()

        cv2.namedWindow(self._warning_window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            self._warning_window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )

        try:
            screen_info = cv2.getWindowImageRect(self._warning_window_name)
            if screen_info[2] > 0 and screen_info[3] > 0:
                target_w, target_h = screen_info[2], screen_info[3]
            else:
                target_w, target_h = 1920, 1080
        except Exception:
            target_w, target_h = 1920, 1080

        img_h, img_w = image.shape[:2]
        scale = max(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        start_x = (new_w - target_w) // 2
        start_y = (new_h - target_h) // 2
        cropped = resized[
            max(0, start_y):start_y + target_h,
            max(0, start_x):start_x + target_w,
        ]

        cv2.imshow(self._warning_window_name, cropped)
        cv2.waitKey(1)

    def _play_audio(self, audio_path: Path) -> None:
        """Start playing an audio file (for fallback meme images)."""
        try:
            pygame.mixer.music.load(str(audio_path))
            pygame.mixer.music.set_volume(self.config.AUDIO_VOLUME)
            pygame.mixer.music.play()
            logger.info(f"Playing audio: {audio_path.name}")
        except Exception as e:
            logger.error(f"Failed to play audio: {e}")

    def _wait_for_audio(self) -> None:
        """Wait for the currently playing audio to finish."""
        max_wait = 30.0
        start = time.time()

        while pygame.mixer.music.get_busy():
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q") or key == 27:
                pygame.mixer.music.stop()
                logger.info("Audio skipped by user")
                break

            if time.time() - start > max_wait:
                pygame.mixer.music.stop()
                logger.warning("Audio warning timed out")
                break

    def _close_warning_display(self) -> None:
        """Close the fullscreen warning window."""
        try:
            cv2.destroyWindow(self._warning_window_name)
            cv2.waitKey(1)
        except Exception:
            pass

    def toggle_mute(self) -> bool:
        """Toggle audio mute state."""
        self.is_muted = not self.is_muted
        if self.is_muted:
            logger.info("Audio MUTED")
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        else:
            logger.info("Audio UNMUTED")
        return self.is_muted

    @staticmethod
    def _generate_fallback_image() -> np.ndarray:
        """Generate a fallback warning image when no memes are available."""
        width, height = 1920, 1080
        image = np.zeros((height, width, 3), dtype=np.uint8)

        for y in range(height):
            ratio = y / height
            image[y, :] = [0, 0, int(40 + 80 * ratio)]

        messages = [
            "PUT YOUR PHONE DOWN!",
            "FOCUS ON YOUR WORK!",
            "STOP SCROLLING!",
            "GET BACK TO WORK!",
            "DISTRACTION DETECTED!",
        ]
        main_text = random.choice(messages)
        sub_text = "You've been distracted for too long..."

        font = cv2.FONT_HERSHEY_DUPLEX
        text_size = cv2.getTextSize(main_text, font, 2.5, 3)[0]
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2 - 40
        cv2.putText(image, main_text, (text_x, text_y), font, 2.5, (255, 255, 255), 3, cv2.LINE_AA)

        sub_size = cv2.getTextSize(sub_text, font, 1.0, 2)[0]
        sub_x = (width - sub_size[0]) // 2
        sub_y = text_y + 80
        cv2.putText(image, sub_text, (sub_x, sub_y), font, 1.0, (150, 150, 255), 2, cv2.LINE_AA)

        pts = np.array([
            [width // 2, text_y - 200],
            [width // 2 - 60, text_y - 100],
            [width // 2 + 60, text_y - 100],
        ], np.int32)
        cv2.fillPoly(image, [pts], (0, 255, 255))
        cv2.putText(image, "!", (width // 2 - 12, text_y - 120), font, 1.5, (0, 0, 0), 3, cv2.LINE_AA)

        return image

    def cleanup(self) -> None:
        """Release all warning system resources."""
        try:
            pygame.mixer.music.stop()
            pygame.mixer.quit()
        except Exception:
            pass
        self._close_warning_display()
        logger.info("Warning system cleaned up")
