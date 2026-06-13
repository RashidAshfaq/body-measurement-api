"""Pydantic schemas for Image upload/status responses."""
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.image import ImageStatus
from app.schemas.measurement import MeasurementOut


class ImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    original_filename: str
    content_type: str
    width_px: int | None
    height_px: int | None
    status: ImageStatus
    error_message: str | None
    created_at: datetime
    processed_at: datetime | None


class ImageWithMeasurementOut(ImageOut):
    measurement: MeasurementOut | None = None
