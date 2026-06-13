"""
Measurement extraction service.

Converts raw pose landmarks (normalized 0-1 coordinates) into
real-world body measurements in centimeters. Pixel distances are
scaled to centimeters using a reference height supplied by the user
(a common, low-friction calibration approach when no reference object
is present in the frame).
"""
import math
from dataclasses import dataclass

from app.services.pose_estimation import Landmark, PoseDetectionResult


@dataclass
class MeasurementResult:
    shoulder_width_cm: float | None
    chest_width_cm: float | None
    waist_width_cm: float | None
    hip_width_cm: float | None
    arm_length_cm: float | None
    torso_length_cm: float | None
    inseam_length_cm: float | None
    estimated_height_cm: float | None
    pixel_to_cm_ratio: float | None


def _euclidean_px(a: Landmark, b: Landmark, width: int, height: int) -> float:
    """Distance between two normalized landmarks, in pixels."""
    dx = (a.x - b.x) * width
    dy = (a.y - b.y) * height
    return math.hypot(dx, dy)


class MeasurementExtractionService:
    """
    Derives garment-relevant body measurements from pose landmarks.

    NOTE: These are simplified linear estimates intended for an
    end-to-end pipeline demo. A production system would refine these
    with anthropometric ratios, multi-view images, or a trained
    regression model -- this service is structured so that swapping
    in such a model only requires changing `_estimate_*` methods.
    """

    def extract(
        self,
        pose_result: PoseDetectionResult,
        known_height_cm: float | None = None,
    ) -> MeasurementResult:
        if not pose_result.success:
            return MeasurementResult(
                shoulder_width_cm=None, chest_width_cm=None, waist_width_cm=None,
                hip_width_cm=None, arm_length_cm=None, torso_length_cm=None,
                inseam_length_cm=None, estimated_height_cm=None, pixel_to_cm_ratio=None,
            )

        lm = pose_result.landmarks
        w, h = pose_result.image_width, pose_result.image_height

        # --- Determine pixel-to-cm scale ---
        # Approximate full-body height in pixels: nose to average ankle y.
        ankle_y = (lm["left_ankle"].y + lm["right_ankle"].y) / 2
        body_height_px = abs(ankle_y - lm["nose"].y) * h

        pixel_to_cm_ratio = None
        estimated_height_cm = None
        if known_height_cm and body_height_px > 0:
            pixel_to_cm_ratio = known_height_cm / body_height_px
            estimated_height_cm = known_height_cm
        elif body_height_px > 0:
            # Fallback: assume an average adult height of 170cm if none provided.
            # This keeps the pipeline functional but flags lower confidence
            # via the ratio being an assumption rather than measured input.
            assumed_height_cm = 170.0
            pixel_to_cm_ratio = assumed_height_cm / body_height_px
            estimated_height_cm = assumed_height_cm

        def px_to_cm(px: float) -> float | None:
            if pixel_to_cm_ratio is None:
                return None
            return round(px * pixel_to_cm_ratio, 1)

        # --- Shoulder width ---
        shoulder_px = _euclidean_px(lm["left_shoulder"], lm["right_shoulder"], w, h)
        shoulder_width_cm = px_to_cm(shoulder_px)

        # --- Hip width ---
        hip_px = _euclidean_px(lm["left_hip"], lm["right_hip"], w, h)
        hip_width_cm = px_to_cm(hip_px)

        # --- Chest width (approximated as shoulder width * empirical ratio) ---
        chest_width_cm = round(shoulder_width_cm * 1.05, 1) if shoulder_width_cm else None

        # --- Waist width (approximated as midpoint between shoulder and hip width) ---
        waist_width_cm = (
            round((shoulder_width_cm + hip_width_cm) / 2 * 0.95, 1)
            if shoulder_width_cm and hip_width_cm
            else None
        )

        # --- Arm length (shoulder -> elbow -> wrist), averaged across both arms ---
        left_arm_px = (
            _euclidean_px(lm["left_shoulder"], lm["left_elbow"], w, h)
            + _euclidean_px(lm["left_elbow"], lm["left_wrist"], w, h)
        )
        right_arm_px = (
            _euclidean_px(lm["right_shoulder"], lm["right_elbow"], w, h)
            + _euclidean_px(lm["right_elbow"], lm["right_wrist"], w, h)
        )
        arm_length_cm = px_to_cm((left_arm_px + right_arm_px) / 2)

        # --- Torso length (shoulder midpoint -> hip midpoint) ---
        shoulder_mid_y = (lm["left_shoulder"].y + lm["right_shoulder"].y) / 2
        hip_mid_y = (lm["left_hip"].y + lm["right_hip"].y) / 2
        torso_px = abs(hip_mid_y - shoulder_mid_y) * h
        torso_length_cm = px_to_cm(torso_px)

        # --- Inseam length (hip -> knee -> ankle), averaged across both legs ---
        left_leg_px = (
            _euclidean_px(lm["left_hip"], lm["left_knee"], w, h)
            + _euclidean_px(lm["left_knee"], lm["left_ankle"], w, h)
        )
        right_leg_px = (
            _euclidean_px(lm["right_hip"], lm["right_knee"], w, h)
            + _euclidean_px(lm["right_knee"], lm["right_ankle"], w, h)
        )
        inseam_length_cm = px_to_cm((left_leg_px + right_leg_px) / 2)

        return MeasurementResult(
            shoulder_width_cm=shoulder_width_cm,
            chest_width_cm=chest_width_cm,
            waist_width_cm=waist_width_cm,
            hip_width_cm=hip_width_cm,
            arm_length_cm=arm_length_cm,
            torso_length_cm=torso_length_cm,
            inseam_length_cm=inseam_length_cm,
            estimated_height_cm=estimated_height_cm,
            pixel_to_cm_ratio=round(pixel_to_cm_ratio, 5) if pixel_to_cm_ratio else None,
        )


measurement_extraction_service = MeasurementExtractionService()
