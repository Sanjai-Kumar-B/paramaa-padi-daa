"""
AI Distraction Detector — Object Detection Module

Uses YOLOv11 (Ultralytics) to detect persons and cell phones in webcam frames.
Implements false-positive reduction through proximity analysis and spatial filtering.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "Ultralytics is required. Install with: pip install ultralytics"
    )

from config import Config

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Represents a single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    center: Tuple[int, int]          # (cx, cy) center point

    @property
    def area(self) -> int:
        """Bounding box area in pixels."""
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class ObjectDetector:
    """
    YOLO-based object detector for person and cell phone detection.

    Handles model loading, inference, bounding box drawing, and
    false-positive reduction through spatial analysis.

    Attributes:
        model: The loaded YOLO model instance.
        config: Application configuration.
        device: Inference device ('cuda' or 'cpu').
    """

    # COCO class names for the classes we care about
    TARGET_CLASSES = {0: "person", 67: "cell phone"}

    def __init__(self, config: Config) -> None:
        """
        Initialize the object detector.

        Args:
            config: Application configuration with model path and thresholds.
        """
        self.config = config
        self._load_model()

    def _load_model(self) -> None:
        """Load the YOLO model with automatic device selection."""
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"PyTorch device: {self.device}")
            if self.device == "cuda":
                logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        except ImportError:
            self.device = "cpu"
            logger.warning("PyTorch not found with CUDA support, using CPU")

        logger.info(f"Loading YOLO model: {self.config.model_path}")
        self.model = YOLO(self.config.model_path)
        logger.info("YOLO model loaded successfully")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run object detection on a single frame.

        Args:
            frame: BGR image from OpenCV (numpy array).

        Returns:
            List of Detection objects for persons and cell phones.
        """
        results = self.model(
            frame,
            conf=self.config.DETECTION_THRESHOLD,
            device=self.device,
            verbose=False,
            classes=[self.config.PERSON_CLASS_ID, self.config.PHONE_CLASS_ID],
        )

        detections: List[Detection] = []

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                class_name = self.TARGET_CLASSES.get(class_id, f"class_{class_id}")

                detections.append(Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                ))

        return detections

    def get_persons(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to return only person detections."""
        return [d for d in detections if d.class_id == self.config.PERSON_CLASS_ID]

    def get_phones(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections to return only cell phone detections."""
        return [d for d in detections if d.class_id == self.config.PHONE_CLASS_ID]

    def is_phone_near_person(
        self,
        phone: Detection,
        person: Detection,
    ) -> bool:
        """
        Check if a phone detection is spatially close to a person.

        Uses Intersection over Union (IoU) between phone and person bounding boxes.
        A phone on a table or far from any person will have low/zero IoU.

        Args:
            phone: Phone detection.
            person: Person detection.

        Returns:
            True if the phone overlaps with the person sufficiently.
        """
        iou = self._compute_iou(phone.bbox, person.bbox)
        # Also check if the phone center is inside the person bbox
        px, py = phone.center
        x1, y1, x2, y2 = person.bbox
        phone_inside_person = x1 <= px <= x2 and y1 <= py <= y2

        return iou >= self.config.PHONE_PERSON_IOU_THRESHOLD or phone_inside_person

    def is_phone_near_face(
        self,
        phone: Detection,
        face_bbox: Optional[Tuple[int, int, int, int]],
        frame_shape: Tuple[int, ...],
    ) -> bool:
        """
        Check if a phone is close to the user's face.

        Args:
            phone: Phone detection.
            face_bbox: Face bounding box (x1, y1, x2, y2) from face detector, or None.
            frame_shape: Shape of the frame (height, width, channels).

        Returns:
            True if the phone is near the face.
        """
        if face_bbox is None:
            return False

        # Compute distance between phone center and face center
        fx = (face_bbox[0] + face_bbox[2]) // 2
        fy = (face_bbox[1] + face_bbox[3]) // 2
        px, py = phone.center

        # Normalize distance by frame diagonal
        frame_h, frame_w = frame_shape[:2]
        diagonal = np.sqrt(frame_w ** 2 + frame_h ** 2)
        distance = np.sqrt((px - fx) ** 2 + (py - fy) ** 2)
        normalized_distance = distance / diagonal

        return normalized_distance < self.config.PHONE_FACE_DISTANCE_RATIO

    def filter_false_positives(
        self,
        phones: List[Detection],
        persons: List[Detection],
        face_bbox: Optional[Tuple[int, int, int, int]],
        frame_shape: Tuple[int, ...],
    ) -> List[Detection]:
        """
        Filter out false-positive phone detections.

        Rejects phones that are:
        - Too small (likely background noise or distant object)
        - Too low in the frame (likely on a table/desk)
        - Not near any detected person
        - Not near the user's face

        Args:
            phones: All phone detections.
            persons: All person detections.
            face_bbox: Face bounding box or None.
            frame_shape: Frame dimensions.

        Returns:
            Filtered list of valid phone detections.
        """
        frame_h, frame_w = frame_shape[:2]
        frame_area = frame_h * frame_w
        valid_phones: List[Detection] = []

        for phone in phones:
            # ── Check 1: Phone must not be too small ──
            area_ratio = phone.area / frame_area
            if area_ratio < self.config.PHONE_MIN_AREA_RATIO:
                logger.debug(f"Rejected phone: too small (area_ratio={area_ratio:.4f})")
                continue

            # ── Check 2: Phone must not be too low (on table) ──
            _, y1, _, y2 = phone.bbox
            phone_bottom_ratio = y2 / frame_h
            phone_top_ratio = y1 / frame_h
            # If the entire phone is in the bottom portion of the frame
            if phone_top_ratio > self.config.PHONE_MAX_Y_RATIO:
                logger.debug(f"Rejected phone: on table (top_ratio={phone_top_ratio:.2f})")
                continue

            # ── Check 3: Phone must be near a person OR near face ──
            near_person = any(
                self.is_phone_near_person(phone, person) for person in persons
            )
            near_face = self.is_phone_near_face(phone, face_bbox, frame_shape)

            if not near_person and not near_face:
                logger.debug("Rejected phone: not near any person or face")
                continue

            valid_phones.append(phone)

        return valid_phones

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        valid_phones: Optional[List[Detection]] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.

        Args:
            frame: BGR image to draw on (modified in-place).
            detections: All detections to draw.
            valid_phones: If provided, phones in this list are drawn differently.

        Returns:
            The annotated frame.
        """
        valid_phone_bboxes = set()
        if valid_phones:
            valid_phone_bboxes = {tuple(p.bbox) for p in valid_phones}

        for det in detections:
            x1, y1, x2, y2 = det.bbox

            if det.class_id == self.config.PERSON_CLASS_ID:
                color = self.config.COLOR_PERSON
            elif det.class_id == self.config.PHONE_CLASS_ID:
                # Red for valid (active) phones, dimmer for rejected
                if tuple(det.bbox) in valid_phone_bboxes:
                    color = self.config.COLOR_PHONE
                else:
                    color = (100, 100, 100)  # Gray for rejected phones
            else:
                color = (200, 200, 200)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label with confidence
            label = f"{det.class_name} {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_w, label_h = label_size

            # Label background
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 5, y1),
                color,
                -1,
            )
            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        return frame

    @staticmethod
    def _compute_iou(
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int],
    ) -> float:
        """
        Compute Intersection over Union between two bounding boxes.

        Args:
            bbox1: First bounding box (x1, y1, x2, y2).
            bbox2: Second bounding box (x1, y1, x2, y2).

        Returns:
            IoU value between 0.0 and 1.0.
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0

        area1 = max(0, bbox1[2] - bbox1[0]) * max(0, bbox1[3] - bbox1[1])
        area2 = max(0, bbox2[2] - bbox2[0]) * max(0, bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0
