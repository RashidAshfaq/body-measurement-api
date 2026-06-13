"""Pydantic schemas for Measurement responses."""
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class MeasurementOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    image_id: uuid.UUID

    shoulder_width_cm: float | None
    chest_width_cm: float | None
    waist_width_cm: float | None
    hip_width_cm: float | None
    arm_length_cm: float | None
    torso_length_cm: float | None
    inseam_length_cm: float | None
    estimated_height_cm: float | None

    detection_confidence: float | None
    created_at: datetime
