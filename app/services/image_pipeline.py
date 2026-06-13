"""
Image processing pipeline.

Orchestrates the end-to-end flow for a single image:
  1. Run pose estimation (CV service)
  2. Extract structured measurements from landmarks
  3. Persist results to the database
  4. Update the image's processing status

This is invoked as a FastAPI BackgroundTask after upload, simulating
an async processing queue (in production this would be a Celery /
RQ / cloud task-queue worker, but the interface here is identical --
swapping the trigger does not require touching this module).
"""
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.image import Image, ImageStatus
from app.models.measurement import Measurement
from app.services.measurement_extraction import measurement_extraction_service
from app.services.pose_estimation import pose_estimation_service


class ImageProcessingPipeline:
    """Coordinates pose estimation + measurement extraction + persistence."""

    def __init__(self, db: Session):
        self.db = db

    def run(self, image_id: UUID, known_height_cm: float | None = None) -> None:
        image = self.db.get(Image, image_id)
        if image is None:
            return

        image.status = ImageStatus.PROCESSING
        self.db.commit()

        try:
            pose_result = pose_estimation_service.detect(image.storage_path)

            if not pose_result.success:
                image.status = ImageStatus.FAILED
                image.error_message = pose_result.error
                image.processed_at = datetime.now(timezone.utc)
                self.db.commit()
                return

            measurements = measurement_extraction_service.extract(
                pose_result, known_height_cm=known_height_cm
            )

            landmarks_json = {
                key: {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                for key, lm in pose_result.landmarks.items()
            }

            measurement = Measurement(
                image_id=image.id,
                shoulder_width_cm=measurements.shoulder_width_cm,
                chest_width_cm=measurements.chest_width_cm,
                waist_width_cm=measurements.waist_width_cm,
                hip_width_cm=measurements.hip_width_cm,
                arm_length_cm=measurements.arm_length_cm,
                torso_length_cm=measurements.torso_length_cm,
                inseam_length_cm=measurements.inseam_length_cm,
                estimated_height_cm=measurements.estimated_height_cm,
                pixel_to_cm_ratio=measurements.pixel_to_cm_ratio,
                landmarks_json=landmarks_json,
                detection_confidence=pose_result.overall_confidence,
            )

            image.width_px = pose_result.image_width
            image.height_px = pose_result.image_height
            image.status = ImageStatus.COMPLETED
            image.processed_at = datetime.now(timezone.utc)

            self.db.add(measurement)
            self.db.commit()

        except Exception as exc:  # noqa: BLE001 - top-level pipeline guard
            self.db.rollback()
            image.status = ImageStatus.FAILED
            image.error_message = str(exc)
            image.processed_at = datetime.now(timezone.utc)
            self.db.commit()
