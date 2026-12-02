import uuid
from typing import Annotated, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlmodel import Session, col, or_, select

from app.core.security import get_current_user
from app.db.session import get_session
from app.models.entities import Cloth, ClothCategory, Season, User
from app.models.schemas import ClothRead, ClothUpdate, GarmentAIAnalysis
from app.services.gemini_service import analyze_garment_image
from app.services.image_service import (
    remove_file_safely,
    validate_and_process_upload,
    write_webp_to_volume,
)

router = APIRouter(prefix="/clothes", tags=["Clothes"])


@router.post("/analyze", response_model=GarmentAIAnalysis)
async def analyze_cloth_photo(
    file: Annotated[UploadFile, File(description="Garment image (JPG, PNG, or WEBP <= 8MB)")],
    current_user: Annotated[User, Depends(get_current_user)],
    language: Annotated[str, Form(max_length=10)] = "en",
) -> GarmentAIAnalysis:
    """
    Validate, orient, and convert the uploaded photo to WebP in memory, then call
    Gemini Vision to auto-detect name, description, category, subcategory, color,
    fit, styles, weather, and season in the requested language ('en' or 'es').
    """
    webp_bytes = await validate_and_process_upload(file)
    return analyze_garment_image(webp_bytes, language=language)


@router.post(
    "",
    response_model=ClothRead,
    status_code=status.HTTP_201_CREATED,
)
async def upload_cloth(
    file: Annotated[UploadFile, File(description="Garment image (JPG, PNG, or WEBP <= 8MB)")],
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
    name: Annotated[Optional[str], Form(max_length=150)] = None,
    description: Annotated[Optional[str], Form(max_length=1000)] = None,
    category: Annotated[Optional[ClothCategory], Form()] = None,
    subcategory: Annotated[Optional[str], Form(max_length=100)] = None,
    color: Annotated[Optional[str], Form(max_length=50)] = None,
    fit: Annotated[Optional[str], Form(max_length=60)] = None,
    styles: Annotated[Optional[str], Form(max_length=250)] = None,
    weather: Annotated[Optional[str], Form(max_length=100)] = None,
    season: Annotated[Optional[Season], Form()] = None,
    is_clean: Annotated[bool, Form()] = True,
    is_favorite: Annotated[bool, Form()] = False,
    auto_fill_with_ai: Annotated[
        bool,
        Form(
            description="If True (or if name/description are omitted), uses Gemini Vision to populate missing fields."
        ),
    ] = False,
    language: Annotated[str, Form(max_length=10)] = "en",
) -> ClothRead:
    """
    Upload a new clothing item:
    1. Validate extension (.jpg, .jpeg, .png, .webp), max size (<= 8MB), and magic bytes.
    2. Auto-orient via EXIF transpose and transform to WebP.
    3. Optionally auto-extract missing garment attributes with Gemini Vision.
    4. Execute atomic Try/Except persistence:
       - Write WebP file into the persistent Docker volume under {user_id}/{cloth_uuid}.webp
       - Insert Cloth row with UUID and relative image_path into PostgreSQL
       - If anything fails, rollback DB session and delete the file from disk.
    """
    webp_bytes = await validate_and_process_upload(file)

    resolved_name = name.strip() if name and name.strip() else None
    resolved_desc = description.strip() if description and description.strip() else None
    resolved_category = category
    resolved_subcategory = subcategory.strip() if subcategory and subcategory.strip() else None
    resolved_color = color.strip() if color and color.strip() else None
    resolved_fit = fit.strip() if fit and fit.strip() else None
    resolved_styles = styles.strip() if styles and styles.strip() else None
    resolved_weather = weather.strip() if weather and weather.strip() else None
    resolved_season = season

    if auto_fill_with_ai or not resolved_name or not resolved_desc:
        ai_tags = analyze_garment_image(webp_bytes, language=language)
        resolved_name = resolved_name or ai_tags.name
        resolved_desc = resolved_desc or ai_tags.description
        resolved_category = resolved_category or ai_tags.category
        resolved_subcategory = resolved_subcategory or ai_tags.subcategory
        resolved_color = resolved_color or ai_tags.color
        resolved_fit = resolved_fit or ai_tags.fit
        if not resolved_styles and ai_tags.styles:
            resolved_styles = ", ".join(ai_tags.styles)
        resolved_weather = resolved_weather or ai_tags.weather
        resolved_season = resolved_season or ai_tags.season

    final_category = resolved_category or ClothCategory.TOP
    final_season = resolved_season or Season.ALL

    cloth_uuid = uuid.uuid4()
    written_abs_path = None

    try:
        relative_path, written_abs_path = write_webp_to_volume(
            user_id=current_user.id,
            cloth_id=cloth_uuid,
            webp_bytes=webp_bytes,
        )

        cloth = Cloth(
            id=cloth_uuid,
            user_id=current_user.id,
            name=resolved_name,
            description=resolved_desc,
            category=final_category,
            subcategory=resolved_subcategory,
            color=resolved_color,
            fit=resolved_fit or "Regular",
            styles=resolved_styles,
            weather=resolved_weather or "Mild / Breezy",
            season=final_season,
            image_path=relative_path,
            is_clean=is_clean,
            is_favorite=is_favorite,
        )
        session.add(cloth)
        session.commit()
        session.refresh(cloth)
        return ClothRead.model_validate(cloth)

    except Exception as exc:
        session.rollback()
        if written_abs_path is not None:
            remove_file_safely(written_abs_path)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist clothing item. File and database changes were rolled back.",
        ) from exc


@router.get("", response_model=List[ClothRead])
def list_clothes(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
    category: Optional[ClothCategory] = Query(default=None),
    season: Optional[Season] = Query(default=None),
    is_clean: Optional[bool] = Query(default=None),
    is_favorite: Optional[bool] = Query(default=None),
    search: Optional[str] = Query(default=None, max_length=100),
) -> List[ClothRead]:
    statement = select(Cloth).where(Cloth.user_id == current_user.id)

    if category is not None:
        statement = statement.where(Cloth.category == category)
    if season is not None:
        statement = statement.where(Cloth.season == season)
    if is_clean is not None:
        statement = statement.where(Cloth.is_clean == is_clean)
    if is_favorite is not None:
        statement = statement.where(Cloth.is_favorite == is_favorite)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        statement = statement.where(
            or_(
                col(Cloth.name).ilike(pattern),
                col(Cloth.description).ilike(pattern),
                col(Cloth.color).ilike(pattern),
                col(Cloth.subcategory).ilike(pattern),
                col(Cloth.styles).ilike(pattern),
            )
        )

    statement = statement.order_by(col(Cloth.created_at).desc())
    clothes = session.exec(statement).all()
    return [ClothRead.model_validate(c) for c in clothes]


@router.get("/{cloth_id}", response_model=ClothRead)
def get_cloth(
    cloth_id: uuid.UUID,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> ClothRead:
    cloth = session.exec(
        select(Cloth).where(
            Cloth.id == cloth_id,
            Cloth.user_id == current_user.id,
        )
    ).first()
    if not cloth:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clothing item not found.",
        )
    return ClothRead.model_validate(cloth)


@router.patch("/{cloth_id}", response_model=ClothRead)
def update_cloth(
    cloth_id: uuid.UUID,
    payload: ClothUpdate,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> ClothRead:
    cloth = session.exec(
        select(Cloth).where(
            Cloth.id == cloth_id,
            Cloth.user_id == current_user.id,
        )
    ).first()
    if not cloth:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clothing item not found.",
        )

    update_data = payload.model_dump(exclude_unset=True)
    if "styles" in update_data and isinstance(update_data["styles"], list):
        update_data["styles"] = ", ".join(
            str(s).strip() for s in update_data["styles"] if str(s).strip()
        )

    for field_name, value in update_data.items():
        setattr(cloth, field_name, value)

    session.add(cloth)
    session.commit()
    session.refresh(cloth)
    return ClothRead.model_validate(cloth)


@router.delete("/{cloth_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_cloth(
    cloth_id: uuid.UUID,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    cloth = session.exec(
        select(Cloth).where(
            Cloth.id == cloth_id,
            Cloth.user_id == current_user.id,
        )
    ).first()
    if not cloth:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clothing item not found.",
        )

    image_path = cloth.image_path
    session.delete(cloth)
    session.commit()
    remove_file_safely(image_path)
