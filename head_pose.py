"""
AI Distraction Detector — Head Pose Estimation Module

Estimates head orientation (pitch, yaw, roll) from 2D facial landmarks
using the Perspective-n-Point (PnP) algorithm. Classifies the head direction
as looking at monitor, left, right, up, or down.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class HeadDirection(Enum):
    """Enumeration of possible head directions."""

    MONITOR = "Looking at Monitor"
    LEFT = "Looking Left"
    RIGHT = "Looking Right"
    UP = "Looking Up"
    DOWN = "Looking Down"
    UNKNOWN = "Unknown"


@dataclass
class HeadPose:
    """
    Head pose estimation result.

    Attributes:
        pitch: Vertical rotation in degrees (positive = looking down).
        yaw: Horizontal rotation in degrees (positive = looking left).
        roll: Tilt rotation in degrees.
        direction: Classified head direction.
        confidence: Estimation confidence (based on reprojection error).
    """

    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    direction: HeadDirection = HeadDirection.UNKNOWN
    confidence: float = 0.0

    @property
    def direction_str(self) -> str:
        """Human-readable direction string."""
        return self.direction.value


class HeadPoseEstimator:
    """
    Estimates head pose from 2D facial landmarks using solvePnP.

    Uses 6 canonical 3D face model points and their corresponding
    2D projections to solve for camera-relative rotation angles.

    The 3D model is a generic face model — actual face proportions
    don't need to match exactly since we only need direction classification.
    """

    # 3D model points of a generic face in world coordinates.
    # These correspond to the 6 landmarks from FaceDetector.POSE_LANDMARKS:
    # [nose_tip, chin, left_eye_outer, right_eye_outer, left_mouth, right_mouth]
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),          # Nose tip (origin)
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),   # Right eye outer corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ], dtype=np.float64)

    def __init__(self, config: Config) -> None:
        """
        Initialize the head pose estimator.

        Args:
            config: Application configuration with head pose thresholds.
        """
        self.config = config
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        self._frame_size: Optional[Tuple[int, int]] = None

        logger.info("Head pose estimator initialized")

    def _get_camera_matrix(self, frame_width: int, frame_height: int) -> np.ndarray:
        """
        Build or return cached camera intrinsic matrix.

        Uses a simple pinhole camera model where the focal length
        is estimated from the frame width.

        Args:
            frame_width: Width of the video frame.
            frame_height: Height of the video frame.

        Returns:
            3x3 camera matrix.
        """
        if self._camera_matrix is not None and self._frame_size == (frame_width, frame_height):
            return self._camera_matrix

        # Approximate focal length from frame width
        focal_length = frame_width
        center_x = frame_width / 2.0
        center_y = frame_height / 2.0

        self._camera_matrix = np.array([
            [focal_length, 0, center_x],
            [0, focal_length, center_y],
            [0, 0, 1],
        ], dtype=np.float64)

        self._frame_size = (frame_width, frame_height)
        return self._camera_matrix

    def estimate(
        self,
        landmarks_2d: np.ndarray,
        frame_shape: Tuple[int, ...],
    ) -> HeadPose:
        """
        Estimate head pose from 2D facial landmark positions.

        Args:
            landmarks_2d: Array of shape (6, 2) with pixel coordinates of
                          [nose, chin, left_eye, right_eye, left_mouth, right_mouth].
            frame_shape: Shape of the frame (height, width, channels).

        Returns:
            HeadPose with angles and classified direction.
        """
        frame_h, frame_w = frame_shape[:2]
        camera_matrix = self._get_camera_matrix(frame_w, frame_h)

        # Solve PnP: find rotation and translation vectors
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            landmarks_2d,
            camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            logger.debug("solvePnP failed")
            return HeadPose()

        # Convert rotation vector to rotation matrix
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)

        # Decompose rotation matrix to Euler angles
        pitch, yaw, roll = self._rotation_matrix_to_euler(rotation_mat)

        # Compute reprojection error for confidence estimation
        projected_points, _ = cv2.projectPoints(
            self.MODEL_POINTS_3D,
            rotation_vec,
            translation_vec,
            camera_matrix,
            self._dist_coeffs,
        )
        projected_2d = projected_points.reshape(-1, 2)
        reproj_error = np.mean(np.linalg.norm(landmarks_2d - projected_2d, axis=1))
        confidence = max(0.0, min(1.0, 1.0 - reproj_error / 50.0))

        # Classify direction based on angles
        direction = self._classify_direction(pitch, yaw)

        return HeadPose(
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            direction=direction,
            confidence=confidence,
        )

    def _classify_direction(self, pitch: float, yaw: float) -> HeadDirection:
        """
        Classify head direction from pitch and yaw angles.

        Pitch: positive = looking down, negative = looking up.
        Yaw: positive = looking left, negative = looking right.

        Args:
            pitch: Vertical angle in degrees.
            yaw: Horizontal angle in degrees.

        Returns:
            Classified HeadDirection.
        """
        # Check vertical first (takes priority for distraction detection)
        if pitch > self.config.HEAD_PITCH_DOWN:
            return HeadDirection.DOWN
        if pitch < self.config.HEAD_PITCH_UP:
            return HeadDirection.UP

        # Check horizontal
        if yaw > self.config.HEAD_YAW_LEFT:
            return HeadDirection.LEFT
        if yaw < self.config.HEAD_YAW_RIGHT:
            return HeadDirection.RIGHT

        # Within thresholds → looking at monitor
        return HeadDirection.MONITOR

    @staticmethod
    def _rotation_matrix_to_euler(rotation_mat: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert a 3x3 rotation matrix to Euler angles (pitch, yaw, roll).

        Uses the decomposition from:
        https://learnopencv.com/rotation-matrix-to-euler-angles/

        Args:
            rotation_mat: 3x3 rotation matrix.

        Returns:
            Tuple of (pitch, yaw, roll) in degrees.
        """
        sy = np.sqrt(rotation_mat[0, 0] ** 2 + rotation_mat[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2(rotation_mat[2, 1], rotation_mat[2, 2])  # Pitch
            y = np.arctan2(-rotation_mat[2, 0], sy)                  # Yaw
            z = np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0])  # Roll
        else:
            x = np.arctan2(-rotation_mat[1, 2], rotation_mat[1, 1])
            y = np.arctan2(-rotation_mat[2, 0], sy)
            z = 0.0

        # Convert to degrees
        pitch = float(np.degrees(x))
        yaw = float(np.degrees(y))
        roll = float(np.degrees(z))

        return pitch, yaw, roll

    def draw_pose(
        self,
        frame: np.ndarray,
        head_pose: HeadPose,
        nose_point: Tuple[int, int],
    ) -> np.ndarray:
        """
        Draw head pose direction indicator on the frame.

        Draws an arrow from the nose indicating gaze direction
        and displays the direction text.

        Args:
            frame: BGR image to annotate.
            head_pose: Estimated head pose.
            nose_point: Nose tip position in pixel coordinates.

        Returns:
            Annotated frame.
        """
        if head_pose.direction == HeadDirection.UNKNOWN:
            return frame

        # Direction arrow — scale based on angle magnitude
        arrow_length = 80
        dx = int(-head_pose.yaw * arrow_length / 45.0)
        dy = int(head_pose.pitch * arrow_length / 45.0)
        end_point = (nose_point[0] + dx, nose_point[1] + dy)

        # Color based on direction
        if head_pose.direction == HeadDirection.MONITOR:
            color = (0, 255, 0)  # Green — good
        elif head_pose.direction == HeadDirection.DOWN:
            color = (0, 0, 255)  # Red — distracted
        else:
            color = (0, 165, 255)  # Orange — warning

        cv2.arrowedLine(frame, nose_point, end_point, color, 2, tipLength=0.3)

        # Direction label
        label = head_pose.direction_str
        cv2.putText(
            frame,
            label,
            (nose_point[0] + 15, nose_point[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        return frame
