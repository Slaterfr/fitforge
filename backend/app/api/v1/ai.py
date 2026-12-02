from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.security import get_current_user
from app.models.entities import User
from app.models.schemas import AITranslateRequest, AITranslateResponse
from app.services.gemini_service import translate_fashion_texts

router = APIRouter(prefix="/ai", tags=["AI Utilities"])


@router.post("/translate", response_model=AITranslateResponse)
def translate_texts(
    payload: AITranslateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> AITranslateResponse:
    """
    Translate saved garment descriptions, titles, or outfit styling notes into
    English ('en') or Spanish ('es') using Gemini.
    """
    translations = translate_fashion_texts(
        texts=payload.texts,
        target_language=payload.target_language,
    )
    return AITranslateResponse(translations=translations)
