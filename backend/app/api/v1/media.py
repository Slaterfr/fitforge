import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from app.core.config import config
from app.core.security import get_current_user
from app.models.entities import User

router = APIRouter(prefix="/media", tags=["Protected Media"])


@router.get("/{user_id}/{filename}")
def get_protected_garment_image(
    user_id: uuid.UUID,
    filename: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    """
    Serve a user's garment WebP image protected by JWT authentication.
    Verifies user ownership and prevents directory traversal.
    """
    if current_user.id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this image.",
        )

    safe_filename = Path(filename).name
    if safe_filename != filename or not safe_filename.endswith(".webp"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid media filename.",
        )

    file_path = Path(config.MEDIA_ROOT) / str(user_id) / safe_filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file not found.",
        )

    return FileResponse(
        path=file_path,
        media_type="image/webp",
        headers={"Cache-Control": "private, max-age=3600"},
    )
