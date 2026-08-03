"""
AI Distraction Detector — Face Detection Module

Uses MediaPipe Face Mesh / Face Landmarker to detect facial landmarks in real-time.
Provides key landmark positions for head pose estimation and proximity analysis.
Supports both legacy MediaPipe solutions and modern MediaPipe Tasks API.
"""

import logging
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    raise ImportError(
        "MediaPipe is required. Install with: pip install mediapipe"
    )

from config import Config

logger = logging.getLogger(__name__)


@dataclass
class FaceLandmarks:
    """Key facial landmarks extracted from Face Mesh."""

    nose_tip: Tuple[int, int] = (0, 0)
    chin: Tuple[int, int] = (0, 0)
    left_eye_inner: Tuple[int, int] = (0, 0)
    right_eye_inner: Tuple[int, int] = (0, 0)
    left_eye_outer: Tuple[int, int] = (0, 0)
    right_eye_outer: Tuple[int, int] = (0, 0)
    left_mouth: Tuple[int, int] = (0, 0)
    right_mouth: Tuple[int, int] = (0, 0)
    left_iris: Tuple[int, int] = (0, 0)
    right_iris: Tuple[int, int] = (0, 0)
    forehead: Tuple[int, int] = (0, 0)


@dataclass
class FaceData:
    """
    Complete face detection result.

    Attributes:
        detected: Whether a face was found.
        landmarks: Key facial landmarks.
        bbox: Face bounding box (x1, y1, x2, y2) in pixel coordinates.
        all_landmarks: Raw list of landmark (x, y) positions.
        confidence: Detection confidence score.
    """

    detected: bool = False
    landmarks: FaceLandmarks = field(default_factory=FaceLandmarks)
    bbox: Optional[Tuple[int, int, int, int]] = None
    all_landmarks: List[Tuple[int, int]] = field(default_factory=list)
    confidence: float = 0.0


class FaceDetector:
    """
    MediaPipe-based face detector.

    Supports both legacy MediaPipe Solutions API and modern Tasks API.
    Detects facial landmarks including iris tracking and extracts
    the key landmarks needed for head pose estimation.
    """

    # MediaPipe landmark indices for key points
    NOSE_TIP = 1
    CHIN = 152
    LEFT_EYE_INNER = 133
    RIGHT_EYE_INNER = 362
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263
    LEFT_MOUTH = 61
    RIGHT_MOUTH = 291
    LEFT_IRIS = 468
    RIGHT_IRIS = 473
    FOREHEAD = 10

    # Indices used for head pose estimation (6 canonical points)
    POSE_LANDMARKS = [
        NOSE_TIP,        # 0: Nose tip
        CHIN,            # 1: Chin
        LEFT_EYE_OUTER,  # 2: Left eye outer corner
        RIGHT_EYE_OUTER, # 3: Right eye outer corner
        LEFT_MOUTH,      # 4: Left mouth corner
        RIGHT_MOUTH,     # 5: Right mouth corner
    ]

    TASK_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    def __init__(self, config: Config) -> None:
        """
        Initialize the face detector.

        Args:
            config: Application configuration.
        """
        self.config = config
        self.use_tasks_api = False
        self.face_mesh = None
        self.landmarker = None

        # Check if legacy solutions API is available
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self.mp_face_mesh = mp.solutions.face_mesh
                self.face_mesh = self.mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                logger.info("MediaPipe Face Mesh (legacy solutions API) initialized")
            except Exception as e:
                logger.warning(f"Legacy Face Mesh failed to init: {e}, falling back to Tasks API")
                self._init_tasks_api()
        else:
            logger.info("MediaPipe Solutions API not present, using Tasks API")
            self._init_tasks_api()

    def _init_tasks_api(self) -> None:
        """Initialize MediaPipe Tasks Vision FaceLandmarker API."""
        self.use_tasks_api = True
        model_path = Path(self.config.BASE_DIR) / "face_landmarker.task"

        if not model_path.exists():
            logger.info(f"Downloading face_landmarker.task model to {model_path}...")
            try:
                urllib.request.urlretrieve(self.TASK_MODEL_URL, str(model_path))
                logger.info("face_landmarker.task downloaded successfully")
            except Exception as e:
                raise RuntimeError(f"Failed to download MediaPipe face_landmarker.task: {e}")

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        logger.info("MediaPipe FaceLandmarker (Tasks API) initialized")

    def detect(self, frame: np.ndarray) -> FaceData:
        """
        Detect face landmarks in a single frame.

        Args:
            frame: BGR image from OpenCV.

        Returns:
            FaceData with landmarks, bounding box, and confidence.
        """
        if self.use_tasks_api:
            return self._detect_tasks(frame)
        else:
            return self._detect_legacy(frame)

    def _detect_legacy(self, frame: np.ndarray) -> FaceData:
        """Legacy solutions API detection logic."""
        face_data = FaceData()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return face_data

        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]

        all_points: List[Tuple[int, int]] = []
        for lm in face_landmarks.landmark:
            px = int(lm.x * w)
            py = int(lm.y * h)
            all_points.append((px, py))

        return self._build_face_data(all_points, w, h)

    def _detect_tasks(self, frame: np.ndarray) -> FaceData:
        """Modern Tasks API detection logic."""
        face_data = FaceData()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        results = self.landmarker.detect(mp_image)
        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return face_data

        landmarks = results.face_landmarks[0]
        h, w = frame.shape[:2]

        all_points: List[Tuple[int, int]] = []
        for lm in landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            all_points.append((px, py))

        return self._build_face_data(all_points, w, h)

    def _build_face_data(self, all_points: List[Tuple[int, int]], w: int, h: int) -> FaceData:
        """Construct FaceData from pixel landmark points."""
        face_data = FaceData()
        face_data.all_landmarks = all_points
        face_data.detected = True
        face_data.confidence = 1.0

        n_pts = len(all_points)

        face_data.landmarks = FaceLandmarks(
            nose_tip=all_points[self.NOSE_TIP] if n_pts > self.NOSE_TIP else (0, 0),
            chin=all_points[self.CHIN] if n_pts > self.CHIN else (0, 0),
            left_eye_inner=all_points[self.LEFT_EYE_INNER] if n_pts > self.LEFT_EYE_INNER else (0, 0),
            right_eye_inner=all_points[self.RIGHT_EYE_INNER] if n_pts > self.RIGHT_EYE_INNER else (0, 0),
            left_eye_outer=all_points[self.LEFT_EYE_OUTER] if n_pts > self.LEFT_EYE_OUTER else (0, 0),
            right_eye_outer=all_points[self.RIGHT_EYE_OUTER] if n_pts > self.RIGHT_EYE_OUTER else (0, 0),
            left_mouth=all_points[self.LEFT_MOUTH] if n_pts > self.LEFT_MOUTH else (0, 0),
            right_mouth=all_points[self.RIGHT_MOUTH] if n_pts > self.RIGHT_MOUTH else (0, 0),
            left_iris=all_points[self.LEFT_IRIS] if n_pts > self.LEFT_IRIS else (0, 0),
            right_iris=all_points[self.RIGHT_IRIS] if n_pts > self.RIGHT_IRIS else (0, 0),
            forehead=all_points[self.FOREHEAD] if n_pts > self.FOREHEAD else (0, 0),
        )

        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]
        padding = 20
        face_data.bbox = (
            max(0, min(xs) - padding),
            max(0, min(ys) - padding),
            min(w, max(xs) + padding),
            min(h, max(ys) + padding),
        )

        return face_data

    def get_pose_landmarks_2d(self, face_data: FaceData) -> Optional[np.ndarray]:
        """
        Extract the 6 canonical 2D landmark positions for head pose estimation.

        Args:
            face_data: Face detection result.

        Returns:
            Numpy array of shape (6, 2) with pixel coordinates, or None if no face.
        """
        if not face_data.detected or not face_data.all_landmarks:
            return None

        points = []
        for idx in self.POSE_LANDMARKS:
            if idx < len(face_data.all_landmarks):
                points.append(face_data.all_landmarks[idx])
            else:
                return None

        return np.array(points, dtype=np.float64)

    def draw_landmarks(
        self,
        frame: np.ndarray,
        face_data: FaceData,
        draw_mesh: bool = False,
    ) -> np.ndarray:
        """
        Draw facial landmarks and bounding box on the frame.

        Args:
            frame: BGR image to annotate.
            face_data: Face detection result.
            draw_mesh: If True, draw the full face mesh.

        Returns:
            Annotated frame.
        """
        if not face_data.detected:
            return frame

        color = self.config.COLOR_FACE

        if face_data.bbox:
            x1, y1, x2, y2 = face_data.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        key_points = [
            ("Nose", face_data.landmarks.nose_tip),
            ("Chin", face_data.landmarks.chin),
            ("L Eye", face_data.landmarks.left_eye_outer),
            ("R Eye", face_data.landmarks.right_eye_outer),
            ("L Mouth", face_data.landmarks.left_mouth),
            ("R Mouth", face_data.landmarks.right_mouth),
        ]

        for name, point in key_points:
            if point != (0, 0):
                cv2.circle(frame, point, 3, color, -1)

        if face_data.landmarks.left_iris != (0, 0):
            cv2.circle(frame, face_data.landmarks.left_iris, 2, (0, 255, 0), -1)
        if face_data.landmarks.right_iris != (0, 0):
            cv2.circle(frame, face_data.landmarks.right_iris, 2, (0, 255, 0), -1)

        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.face_mesh is not None:
            self.face_mesh.close()
        if self.landmarker is not None:
            self.landmarker.close()
        logger.info("Face detector closed")
