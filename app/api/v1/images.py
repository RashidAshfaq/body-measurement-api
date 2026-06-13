"""
Image upload and processing endpoints.

POST /images/upload   -> intake an image, store it, kick off async processing
GET  /images/{id}      -> check processing status
GET  /images/{id}/measurement -> retrieve extracted measurements
"""
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import SessionLocal, get_db
from app.models.image import Image, ImageStatus
from app.models.measurement import Measurement
from app.models.user import User
from app.schemas.image import ImageOut, ImageWithMeasurementOut
from app.schemas.measurement import MeasurementOut
from app.services.image_pipeline import ImageProcessingPipeline
from app.services.storage import image_storage

router = APIRouter(prefix="/images", tags=["images"])
settings = get_settings()


def _process_image_task(image_id: uuid.UUID, known_height_cm: float | None) -> None:
    """
    Background task entrypoint. Opens its own DB session because the
    request-scoped session is closed before this task runs.
    """
    db = SessionLocal()
    try:
        pipeline = ImageProcessingPipeline(db)
        pipeline.run(image_id, known_height_cm=known_height_cm)
    finally:
        db.close()


@router.post("/upload", response_model=ImageOut, status_code=status.HTTP_202_ACCEPTED)
def upload_image(
    background_tasks: BackgroundTasks,
    user_id: uuid.UUID = Form(...),
    known_height_cm: float | None = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Image:
    """
    Accept an image upload, validate it, persist it to storage, create
    the DB record, and queue async processing (pose estimation +
    measurement extraction).
    """
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    if file.content_type not in settings.allowed_image_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type: {file.content_type}. "
                   f"Allowed: {settings.allowed_image_types}",
        )

    content = file.file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds max size of {settings.max_upload_size_mb}MB",
        )

    image = Image(
        user_id=user.id,
        original_filename=file.filename,
        content_type=file.content_type,
        status=ImageStatus.PENDING,
        storage_path="",  # set after saving
    )
    db.add(image)
    db.commit()
    db.refresh(image)

    storage_path = image_storage.save(user.id, image.id, file.filename, content)
    image.storage_path = storage_path
    db.commit()
    db.refresh(image)

    # Queue async processing -- pose estimation + measurement extraction.
    background_tasks.add_task(_process_image_task, image.id, known_height_cm)

    return image


@router.get("/{image_id}", response_model=ImageWithMeasurementOut)
def get_image(image_id: uuid.UUID, db: Session = Depends(get_db)) -> Image:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    return image


@router.get("/{image_id}/measurement", response_model=MeasurementOut)
def get_measurement(image_id: uuid.UUID, db: Session = Depends(get_db)) -> Measurement:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")

    if image.status != ImageStatus.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Image processing not yet completed (status: {image.status.value})",
        )

    if image.measurement is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Measurement not found")

    return image.measurement
