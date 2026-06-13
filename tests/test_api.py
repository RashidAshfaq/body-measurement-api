"""
End-to-end API tests for the body measurement pipeline.

Uses SQLite for test speed/isolation and monkeypatches the pose
estimation service so tests don't depend on the MediaPipe model file
being present (the model is downloaded separately, see
scripts/download_model.sh). Measurement-extraction math itself is
exercised with realistic landmark coordinates.
"""
import struct
import zlib

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import pose_estimation
from app.services.pose_estimation import Landmark, PoseDetectionResult


FAKE_LANDMARKS = {
    "nose": Landmark("nose", 0.5, 0.05, 0.0, 0.99),
    "left_shoulder": Landmark("left_shoulder", 0.40, 0.20, 0.0, 0.95),
    "right_shoulder": Landmark("right_shoulder", 0.60, 0.20, 0.0, 0.95),
    "left_hip": Landmark("left_hip", 0.42, 0.55, 0.0, 0.9),
    "right_hip": Landmark("right_hip", 0.58, 0.55, 0.0, 0.9),
    "left_elbow": Landmark("left_elbow", 0.35, 0.35, 0.0, 0.9),
    "right_elbow": Landmark("right_elbow", 0.65, 0.35, 0.0, 0.9),
    "left_wrist": Landmark("left_wrist", 0.33, 0.50, 0.0, 0.9),
    "right_wrist": Landmark("right_wrist", 0.67, 0.50, 0.0, 0.9),
    "left_knee": Landmark("left_knee", 0.43, 0.75, 0.0, 0.9),
    "right_knee": Landmark("right_knee", 0.57, 0.75, 0.0, 0.9),
    "left_ankle": Landmark("left_ankle", 0.44, 0.95, 0.0, 0.9),
    "right_ankle": Landmark("right_ankle", 0.56, 0.95, 0.0, 0.9),
}


def _fake_detect_success(self, image_path):
    return PoseDetectionResult(
        success=True, landmarks=FAKE_LANDMARKS,
        image_width=600, image_height=1200, overall_confidence=0.93,
    )


def _fake_detect_no_person(self, image_path):
    return PoseDetectionResult(
        success=False, landmarks={}, image_width=600, image_height=1200,
        overall_confidence=0.0, error="No person detected in image",
    )


def _make_png_bytes() -> bytes:
    width, height = 10, 10
    raw = b"\x00" + b"\xff\x00\x00" * width
    raw *= height

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    return png


@pytest.fixture()
def client():
    from app.db.session import Base, engine

    with TestClient(app) as c:
        yield c

    # Clean all tables after each test instead of deleting the db file,
    # which avoids races with SQLAlchemy's pooled connections.
    with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())


def _create_user(client) -> str:
    r = client.post("/api/v1/users", json={"full_name": "Test User", "email": "test@example.com"})
    assert r.status_code == 201
    return r.json()["id"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_create_and_get_user(client):
    user_id = _create_user(client)

    r = client.get(f"/api/v1/users/{user_id}")
    assert r.status_code == 200
    assert r.json()["email"] == "test@example.com"


def test_duplicate_email_rejected(client):
    _create_user(client)
    r = client.post("/api/v1/users", json={"full_name": "Other", "email": "test@example.com"})
    assert r.status_code == 409


def test_upload_and_process_image_success(client, monkeypatch):
    monkeypatch.setattr(pose_estimation.PoseEstimationService, "detect", _fake_detect_success)

    user_id = _create_user(client)
    r = client.post(
        "/api/v1/images/upload",
        data={"user_id": user_id, "known_height_cm": "175"},
        files={"file": ("test.png", _make_png_bytes(), "image/png")},
    )
    assert r.status_code == 202
    image_id = r.json()["id"]
    assert r.json()["status"] == "pending"

    # Background task runs synchronously within TestClient's request lifecycle
    r = client.get(f"/api/v1/images/{image_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "completed"
    assert body["width_px"] == 600
    assert body["height_px"] == 1200
    assert body["measurement"] is not None
    assert body["measurement"]["estimated_height_cm"] == 175.0
    assert body["measurement"]["shoulder_width_cm"] > 0

    r = client.get(f"/api/v1/images/{image_id}/measurement")
    assert r.status_code == 200
    assert r.json()["detection_confidence"] == pytest.approx(0.93, rel=1e-2)


def test_upload_no_person_detected(client, monkeypatch):
    monkeypatch.setattr(pose_estimation.PoseEstimationService, "detect", _fake_detect_no_person)

    user_id = _create_user(client)
    r = client.post(
        "/api/v1/images/upload",
        data={"user_id": user_id},
        files={"file": ("test.png", _make_png_bytes(), "image/png")},
    )
    image_id = r.json()["id"]

    r = client.get(f"/api/v1/images/{image_id}")
    body = r.json()
    assert body["status"] == "failed"
    assert "No person detected" in body["error_message"]

    r = client.get(f"/api/v1/images/{image_id}/measurement")
    assert r.status_code == 409


def test_upload_invalid_content_type(client):
    user_id = _create_user(client)
    r = client.post(
        "/api/v1/images/upload",
        data={"user_id": user_id},
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 415


def test_upload_unknown_user(client, monkeypatch):
    monkeypatch.setattr(pose_estimation.PoseEstimationService, "detect", _fake_detect_success)
    r = client.post(
        "/api/v1/images/upload",
        data={"user_id": "00000000-0000-0000-0000-000000000000"},
        files={"file": ("test.png", _make_png_bytes(), "image/png")},
    )
    assert r.status_code == 404


def test_measurement_extraction_math():
    """Unit test for the measurement extraction service in isolation."""
    from app.services.measurement_extraction import measurement_extraction_service

    pose_result = PoseDetectionResult(
        success=True, landmarks=FAKE_LANDMARKS,
        image_width=600, image_height=1200, overall_confidence=0.93,
    )
    result = measurement_extraction_service.extract(pose_result, known_height_cm=180)

    assert result.estimated_height_cm == 180
    assert result.pixel_to_cm_ratio is not None
    assert result.shoulder_width_cm > result.hip_width_cm  # sanity check on test landmarks
    assert result.arm_length_cm > 0
    assert result.inseam_length_cm > 0


def test_measurement_extraction_failed_pose():
    from app.services.measurement_extraction import measurement_extraction_service

    pose_result = PoseDetectionResult(
        success=False, landmarks={}, image_width=0, image_height=0,
        overall_confidence=0.0, error="No person detected",
    )
    result = measurement_extraction_service.extract(pose_result)
    assert result.shoulder_width_cm is None
    assert result.estimated_height_cm is None
