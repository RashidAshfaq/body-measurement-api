"""
Pose estimation service.

Wraps MediaPipe's PoseLandmarker (Tasks API) to detect body landmarks
from an image and exposes a clean internal interface that the
measurement service consumes. This isolates the third-party CV SDK
behind a small contract -- if the underlying model is swapped (e.g.
for a custom-trained model or a hosted CV API), only this module
changes.

Requires the pose_landmarker model bundle to be downloaded locally.
See scripts/download_model.sh.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from mediapipe import Image as MPImage, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmark,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "pose_landmarker_lite.task"


@dataclass
class Landmark:
    """A single body landmark in normalized image coordinates."""
    name: str
    x: float  # normalized 0-1, left -> right
    y: float  # normalized 0-1, top -> bottom
    z: float  # normalized depth (relative to hips)
    visibility: float  # model confidence this point is visible, 0-1


@dataclass
class PoseDetectionResult:
    """Result of running pose detection on an image."""
    success: bool
    landmarks: dict[str, Landmark]
    image_width: int
    image_height: int
    overall_confidence: float
    error: str | None = None


# Landmarks we care about for body-measurement extraction, mapped from
# MediaPipe's PoseLandmark enum to human-readable keys.
RELEVANT_LANDMARKS = {
    "left_shoulder": PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": PoseLandmark.RIGHT_SHOULDER,
    "left_hip": PoseLandmark.LEFT_HIP,
    "right_hip": PoseLandmark.RIGHT_HIP,
    "left_elbow": PoseLandmark.LEFT_ELBOW,
    "right_elbow": PoseLandmark.RIGHT_ELBOW,
    "left_wrist": PoseLandmark.LEFT_WRIST,
    "right_wrist": PoseLandmark.RIGHT_WRIST,
    "left_knee": PoseLandmark.LEFT_KNEE,
    "right_knee": PoseLandmark.RIGHT_KNEE,
    "left_ankle": PoseLandmark.LEFT_ANKLE,
    "right_ankle": PoseLandmark.RIGHT_ANKLE,
    "nose": PoseLandmark.NOSE,
}


class PoseEstimationService:
    """Thin wrapper around MediaPipe PoseLandmarker for single-image inference."""

    def __init__(self, model_path: Path | None = None, min_detection_confidence: float = 0.5):
        self._model_path = model_path or MODEL_PATH
        self._min_detection_confidence = min_detection_confidence
        self._landmarker: PoseLandmarker | None = None

    def _get_landmarker(self) -> PoseLandmarker:
        if self._landmarker is None:
            if not self._model_path.exists():
                raise FileNotFoundError(
                    f"Pose landmarker model not found at {self._model_path}. "
                    f"Run scripts/download_model.sh to fetch it."
                )
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=RunningMode.IMAGE,
                min_pose_detection_confidence=self._min_detection_confidence,
                min_pose_presence_confidence=self._min_detection_confidence,
                num_poses=1,
            )
            self._landmarker = PoseLandmarker.create_from_options(options)
        return self._landmarker

    def detect(self, image_path: str) -> PoseDetectionResult:
        """
        Run pose detection on the image at `image_path`.

        Returns a PoseDetectionResult containing normalized landmark
        coordinates for the subset of landmarks needed for measurement
        extraction, plus an overall confidence score.
        """
        image = cv2.imread(image_path)
        if image is None:
            return PoseDetectionResult(
                success=False, landmarks={}, image_width=0, image_height=0,
                overall_confidence=0.0, error=f"Could not read image at {image_path}",
            )

        height, width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = MPImage(image_format=ImageFormat.SRGB, data=image_rgb)

        try:
            landmarker = self._get_landmarker()
        except FileNotFoundError as exc:
            return PoseDetectionResult(
                success=False, landmarks={}, image_width=width, image_height=height,
                overall_confidence=0.0, error=str(exc),
            )

        result = landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return PoseDetectionResult(
                success=False, landmarks={}, image_width=width, image_height=height,
                overall_confidence=0.0, error="No person detected in image",
            )

        all_landmarks = result.pose_landmarks[0]
        extracted: dict[str, Landmark] = {}
        visibilities: list[float] = []

        for key, landmark_enum in RELEVANT_LANDMARKS.items():
            lm = all_landmarks[landmark_enum.value]
            visibility = lm.visibility if lm.visibility is not None else 1.0
            extracted[key] = Landmark(
                name=key, x=lm.x, y=lm.y, z=lm.z, visibility=visibility
            )
            visibilities.append(visibility)

        overall_confidence = float(np.mean(visibilities)) if visibilities else 0.0

        return PoseDetectionResult(
            success=True,
            landmarks=extracted,
            image_width=width,
            image_height=height,
            overall_confidence=overall_confidence,
        )


pose_estimation_service = PoseEstimationService()
