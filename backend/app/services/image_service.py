import io
import uuid
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import config

# Prevent decompression bomb attacks on the VPS (max 25 megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CHUNK_SIZE = 64 * 1024  # 64 KB chunks
MAX_DIMENSION = 1920
WEBP_QUALITY = 82


def validate_extension(filename: str | None) -> str:
    """Validate that the uploaded filename has an allowed image extension."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed extensions: .jpg, .jpeg, .png, .webp",
        )
    return ext


def detect_magic_byte_format(raw_bytes: bytes) -> str:
    """
    Inspect the leading magic bytes of the file buffer to ensure it is a genuine
    JPEG, PNG, or WEBP file and not a disguised executable or text file.
    """
    if len(raw_bytes) < 12:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is too small or empty to be a valid image.",
        )

    # JPEG magic bytes: FF D8 FF
    if raw_bytes[:3] == b"\xff\xd8\xff":
        return "jpeg"

    # PNG magic bytes: 89 50 4E 47 0D 0A 1A 0A
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"

    # WEBP magic bytes: "RIFF" + 4-byte size + "WEBP"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "webp"

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Invalid file signature (magic bytes). The file is not a genuine JPG, PNG, or WEBP image.",
    )


async def read_bounded_upload(
    upload_file: UploadFile,
    max_bytes: int | None = None,
) -> bytes:
    """
    Read the UploadFile stream in chunks, aborting immediately if total bytes
    exceed max_bytes (defaults to config.MAX_UPLOAD_BYTES = 8 MB).
    """
    limit = max_bytes if max_bytes is not None else config.MAX_UPLOAD_BYTES
    buffer = bytearray()

    while True:
        chunk = await upload_file.read(CHUNK_SIZE)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > limit:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image exceeds the maximum allowed size of {limit // (1024 * 1024)} MB.",
            )

    if len(buffer) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return bytes(buffer)


def transform_to_upright_webp(raw_bytes: bytes) -> bytes:
    """
    1. Open raw image bytes with Pillow and verify pixel integrity.
    2. Apply ImageOps.exif_transpose() so horizontal/rotated mobile photos are oriented upright.
    3. Normalize color space (RGBA for transparent images, RGB otherwise).
    4. Downscale only if dimensions exceed 1920x1920 (preserving aspect ratio).
    5. Encode to WebP bytes.
    """
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()  # Force decoding pixel data to catch corrupt/truncated payloads

            # Auto-rotate/flip according to EXIF Orientation tag (e.g. phone photos)
            oriented = ImageOps.exif_transpose(img)

            # Normalize color mode for WebP encoding
            if oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            ):
                normalized = oriented.convert("RGBA")
            else:
                normalized = oriented.convert("RGB")

            # Cap maximum resolution while preserving aspect ratio
            if (
                normalized.width > MAX_DIMENSION
                or normalized.height > MAX_DIMENSION
            ):
                normalized.thumbnail(
                    (MAX_DIMENSION, MAX_DIMENSION),
                    Image.Resampling.LANCZOS,
                )

            output_buffer = io.BytesIO()
            normalized.save(
                output_buffer,
                format="WEBP",
                quality=WEBP_QUALITY,
                method=4,
            )
            return output_buffer.getvalue()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image resolution exceeds safe pixel limits.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted or unreadable image file.",
        ) from exc


async def validate_and_process_upload(upload_file: UploadFile) -> bytes:
    """
    Complete validation and transformation pipeline:
    - Extension validation (.jpg, .jpeg, .png, .webp)
    - Streamed 8 MB size cap check
    - Magic-byte header check
    - EXIF orientation rotation & WebP encoding
    """
    validate_extension(upload_file.filename)
    raw_bytes = await read_bounded_upload(upload_file)
    detect_magic_byte_format(raw_bytes)
    return transform_to_upright_webp(raw_bytes)


def write_webp_to_volume(
    user_id: uuid.UUID,
    cloth_id: uuid.UUID,
    webp_bytes: bytes,
    media_root: Path | None = None,
) -> Tuple[str, Path]:
    """
    Write WebP image bytes into the persistent Docker volume under:
      {MEDIA_ROOT}/{user_id}/{cloth_id}.webp
    Returns (relative_path_str, absolute_file_path).
    """
    root = Path(media_root) if media_root is not None else Path(config.MEDIA_ROOT)
    relative_path = f"{user_id}/{cloth_id}.webp"
    absolute_path = root / str(user_id) / f"{cloth_id}.webp"

    absolute_path.parent.mkdir(parents=True, exist_ok=True)
    absolute_path.write_bytes(webp_bytes)

    return relative_path, absolute_path


def remove_file_safely(
    relative_or_abs_path: str | Path,
    media_root: Path | None = None,
) -> None:
    """
    Safely delete an image file from disk (used for DB rollback cleanup and item deletion).
    Never raises an error if the file is already absent.
    """
    try:
        path_obj = Path(relative_or_abs_path)
        if not path_obj.is_absolute():
            root = (
                Path(media_root)
                if media_root is not None
                else Path(config.MEDIA_ROOT)
            )
            path_obj = root / path_obj
        if path_obj.exists() and path_obj.is_file():
            path_obj.unlink(missing_ok=True)
    except OSError:
        # Best-effort cleanup during rollback
        pass
