import io
from pathlib import Path

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.services.image_service import (
    detect_magic_byte_format,
    transform_to_upright_webp,
    validate_and_process_upload,
    validate_extension,
)
from tests.conftest import make_test_image_bytes


def test_validate_extension_accepts_allowed_and_rejects_others():
    assert validate_extension("shirt.JPG") == ".jpg"
    assert validate_extension("jacket.png") == ".png"
    assert validate_extension("pants.webp") == ".webp"

    with pytest.raises(HTTPException) as exc_info:
        validate_extension("malware.exe")
    assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as exc_info2:
        validate_extension("vector.svg")
    assert exc_info2.value.status_code == 400


def test_magic_bytes_rejects_masked_file_as_png():
    fake_png_bytes = b"MZ\x90\x00\x03\x00\x00\x00this-is-an-exe-masked-as-png"
    with pytest.raises(HTTPException) as exc_info:
        detect_magic_byte_format(fake_png_bytes)
    assert exc_info.value.status_code == 400
    assert "magic bytes" in exc_info.value.detail.lower()


def test_magic_bytes_recognizes_jpg_png_webp():
    jpg_bytes = make_test_image_bytes(fmt="JPEG")
    png_bytes = make_test_image_bytes(fmt="PNG")
    webp_bytes = make_test_image_bytes(fmt="WEBP")

    assert detect_magic_byte_format(jpg_bytes) == "jpeg"
    assert detect_magic_byte_format(png_bytes) == "png"
    assert detect_magic_byte_format(webp_bytes) == "webp"


@pytest.mark.anyio
async def test_upload_rejects_file_over_8mb():
    # Create an 8 MB + 1 byte stream with PNG magic header
    oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (8 * 1024 * 1024))
    upload = UploadFile(filename="huge.png", file=io.BytesIO(oversized))

    with pytest.raises(HTTPException) as exc_info:
        await validate_and_process_upload(upload)
    assert exc_info.value.status_code == 413


def test_exif_horizontal_phone_photo_is_rotated_upright_and_converted_to_webp():
    # Create a 240x120 horizontal JPEG with EXIF Orientation=6 (Rotate 90 CW)
    horizontal_jpeg = make_test_image_bytes(
        fmt="JPEG",
        size=(240, 120),
        exif_orientation=6,
    )

    webp_bytes = transform_to_upright_webp(horizontal_jpeg)
    assert detect_magic_byte_format(webp_bytes) == "webp"

    with Image.open(io.BytesIO(webp_bytes)) as result_img:
        assert result_img.format == "WEBP"
        # After exif_transpose, dimensions should be swapped to 120x240 upright portrait
        assert result_img.size == (120, 240)


def test_atomic_rollback_removes_file_if_database_commit_fails(
    client,
    db_session,
    temp_media_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # 1. Register user
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "rollback@example.com",
            "username": "rollbackuser",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]

    # 2. Force session.commit to fail during Cloth insert
    def _failing_commit():
        raise RuntimeError("Simulated database failure on commit")

    monkeypatch.setattr(db_session, "commit", _failing_commit)

    img_bytes = make_test_image_bytes(fmt="PNG")
    response = client.post(
        "/api/v1/clothes",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("jacket.png", img_bytes, "image/png")},
        data={
            "name": "Leather Jacket",
            "description": "Black biker leather jacket",
            "category": "outerwear",
        },
    )
    assert response.status_code == 500

    # Verify zero .webp files remain in the Docker volume directory!
    webp_files = list(temp_media_dir.rglob("*.webp"))
    assert webp_files == []
