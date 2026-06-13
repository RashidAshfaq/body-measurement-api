# Body Measurement API

A backend service for a fashion-tech platform that automates body
measurement extraction from images using pose-estimation-based
computer vision, and exposes the results via a clean REST API.

This project demonstrates the core architecture pattern requested for
the role: **image intake -> CV/pose estimation -> measurement
extraction -> structured storage**, built with a clean separation
between API, domain/services, and infrastructure layers so it can be
extended toward pattern generation in a follow-up phase.

## Architecture

```
app/
  main.py              # FastAPI app, startup wiring
  core/
    config.py          # Environment-driven settings (pydantic-settings)
  db/
    session.py         # SQLAlchemy engine/session, declarative Base
  models/               # ORM models (User, Image, Measurement)
  schemas/              # Pydantic request/response schemas
  services/
    storage.py              # Image storage abstraction (local disk; swappable for S3/GCS)
    pose_estimation.py      # MediaPipe PoseLandmarker wrapper -> normalized landmarks
    measurement_extraction.py  # Landmarks -> body measurements (cm)
    image_pipeline.py       # Orchestrates the end-to-end processing pipeline
  api/v1/
    users.py            # User endpoints
    images.py           # Image upload, status, measurement retrieval
alembic/                 # Database migrations
tests/                   # Pytest suite (API + unit tests)
scripts/download_model.sh  # Fetches the MediaPipe pose model bundle
```

### Data flow

1. **Upload** (`POST /api/v1/images/upload`): client uploads an image
   for a given user (optionally with a known height in cm for
   calibration). The image is validated, stored on disk, and an
   `images` row is created with status `pending`. Processing is
   queued as a background task.
2. **Processing pipeline** (`ImageProcessingPipeline`):
   - Runs MediaPipe Pose Landmarker on the image to extract body
     landmarks (shoulders, hips, elbows, wrists, knees, ankles, nose).
   - `MeasurementExtractionService` converts normalized landmark
     distances into centimeter measurements (shoulder width, chest,
     waist, hips, arm length, torso length, inseam, estimated height),
     using the known height (or a fallback assumption) to calibrate
     the pixel-to-cm ratio.
   - Persists a `measurements` row linked to the image, including the
     raw landmark JSON for audit/debugging, and updates the image
     status to `completed` or `failed`.
3. **Retrieval**:
   - `GET /api/v1/images/{id}` returns image + processing status (and
     measurement if completed).
   - `GET /api/v1/images/{id}/measurement` returns the structured
     measurement record.

## Setup

### 1. Clone & install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the pose estimation model

```bash
chmod +x scripts/download_model.sh
./scripts/download_model.sh
```

This downloads `pose_landmarker_lite.task` into `models/`, used by
`app/services/pose_estimation.py`.

### 3. Configure environment

```bash
cp .env.example .env
# edit .env with your PostgreSQL connection string
```

### 4. Set up the database

Using a local PostgreSQL instance (or `docker compose up db`):

```bash
alembic upgrade head
```

### 5. Run the API

```bash
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs (Swagger UI).

## Running with Docker

```bash
docker compose up --build
```

This starts PostgreSQL and the API together. The API will be
available at `http://localhost:8000`.

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

Tests run against SQLite for speed/isolation and mock the pose
estimation step (so they don't require the model file), while
exercising the full upload -> process -> retrieve flow and the
measurement-extraction math directly.

## Example usage

```bash
# Create a user
curl -X POST http://localhost:8000/api/v1/users \
  -H "Content-Type: application/json" \
  -d '{"full_name": "Jane Doe", "email": "jane@example.com"}'

# Upload an image (replace USER_ID and path to image)
curl -X POST http://localhost:8000/api/v1/images/upload \
  -F "user_id=USER_ID" \
  -F "known_height_cm=170" \
  -F "file=@/path/to/photo.jpg"

# Check status / get results
curl http://localhost:8000/api/v1/images/IMAGE_ID
curl http://localhost:8000/api/v1/images/IMAGE_ID/measurement
```

## Notes on extending toward pattern generation

The `Measurement` model and `measurements` table are designed as the
hand-off point to a future pattern-generation service: given a
completed measurement record, a separate service/module could consume
`shoulder_width_cm`, `chest_width_cm`, `torso_length_cm`, etc. to
generate garment pattern parameters, without needing to touch the
image-intake or CV layers.
