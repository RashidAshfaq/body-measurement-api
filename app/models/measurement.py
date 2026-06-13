"""
Measurement model - structured body measurements extracted from an image
via the pose-estimation / landmark-detection pipeline.

Values are stored in centimeters. `landmarks_json` retains the raw
normalized landmark coordinates returned by the CV service, providing
a full audit trail and enabling future re-computation without
re-running detection.
"""
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, JSON, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class Measurement(Base):
    __tablename__ = "measurements"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("images.id", ondelete="CASCADE"), unique=True, nullable=False
    )

    # Core measurements derived from pose landmarks (in centimeters).
    shoulder_width_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    chest_width_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    waist_width_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    hip_width_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    arm_length_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    torso_length_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    inseam_length_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_height_cm: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Reference scale used to convert normalized pixel distances to cm.
    # e.g. derived from a known reference object or user-provided height.
    pixel_to_cm_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Raw landmark output from the pose-estimation model (audit trail).
    landmarks_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    # Confidence score reported by the CV model (0.0 - 1.0).
    detection_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    image: Mapped["Image"] = relationship(back_populates="measurement")
