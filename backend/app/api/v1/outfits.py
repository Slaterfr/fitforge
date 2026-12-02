import uuid
from datetime import datetime, timezone
from typing import Annotated, List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session, col, select

from app.core.security import get_current_user
from app.db.session import get_session
from app.models.entities import Cloth, Outfit, OutfitClothLink, User
from app.models.schemas import (
    AIOutfitConsultRequest,
    AIOutfitProposal,
    ClothRead,
    OutfitClothItemRead,
    OutfitCreate,
    OutfitItemInput,
    OutfitRead,
)
from app.services.gemini_service import (
    generate_outfit_recommendation,
    generate_outfit_recommendations_batch,
)

router = APIRouter(prefix="/outfits", tags=["Outfits & AI Stylist"])


def _build_outfit_read(session: Session, outfit: Outfit) -> OutfitRead:
    """Hydrate OutfitRead including ordered OutfitClothLink slot roles and ClothRead items."""
    statement = (
        select(OutfitClothLink, Cloth)
        .join(Cloth, OutfitClothLink.cloth_id == Cloth.id)
        .where(OutfitClothLink.outfit_id == outfit.id)
    )
    rows = session.exec(statement).all()
    items = [
        OutfitClothItemRead(
            cloth=ClothRead.model_validate(cloth),
            slot_role=link.slot_role,
        )
        for link, cloth in rows
    ]
    return OutfitRead(
        id=outfit.id,
        user_id=outfit.user_id,
        name=outfit.name,
        description=outfit.description,
        occasion=outfit.occasion,
        weather=outfit.weather,
        ai_reasoning=outfit.ai_reasoning,
        is_ai_generated=outfit.is_ai_generated,
        created_at=outfit.created_at,
        items=items,
    )


def _persist_outfit(
    session: Session,
    user_id: uuid.UUID,
    payload: OutfitCreate,
) -> OutfitRead:
    requested_ids = list({item.cloth_id for item in payload.items})
    owned_clothes = session.exec(
        select(Cloth).where(
            Cloth.user_id == user_id,
            col(Cloth.id).in_(requested_ids),
        )
    ).all()
    owned_by_id = {c.id: c for c in owned_clothes}

    missing = [str(cid) for cid in requested_ids if cid not in owned_by_id]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"One or more clothing items were not found in your wardrobe: {', '.join(missing)}",
        )

    outfit = Outfit(
        id=uuid.uuid4(),
        user_id=user_id,
        name=payload.name.strip(),
        description=payload.description.strip() if payload.description else None,
        occasion=payload.occasion.strip() if payload.occasion else None,
        weather=payload.weather.strip() if payload.weather else None,
        ai_reasoning=payload.ai_reasoning,
        is_ai_generated=payload.is_ai_generated,
    )
    session.add(outfit)
    session.flush()

    seen_cloth_ids: set[uuid.UUID] = set()
    for item in payload.items:
        if item.cloth_id in seen_cloth_ids:
            continue
        seen_cloth_ids.add(item.cloth_id)
        link = OutfitClothLink(
            outfit_id=outfit.id,
            cloth_id=item.cloth_id,
            slot_role=item.slot_role,
        )
        session.add(link)

    session.commit()
    session.refresh(outfit)
    return _build_outfit_read(session, outfit)


def _proposal_to_outfit_read(
    proposal: AIOutfitProposal,
    payload: AIOutfitConsultRequest,
    session: Session,
    current_user: User,
    clothes_by_id: dict[uuid.UUID, Cloth],
) -> OutfitRead:
    outfit_items = [
        OutfitItemInput(
            cloth_id=uuid.UUID(piece.cloth_id),
            slot_role=piece.slot_role,
        )
        for piece in proposal.selected_pieces
    ]

    create_payload = OutfitCreate(
        name=proposal.name,
        description=payload.prompt or f"{payload.occasion or 'Lookbook'} · {payload.weather or 'All Weather'}",
        occasion=proposal.occasion or payload.occasion,
        weather=payload.weather,
        ai_reasoning=proposal.ai_reasoning,
        is_ai_generated=True,
        items=outfit_items,
    )

    if payload.save_immediately:
        return _persist_outfit(
            session=session,
            user_id=current_user.id,
            payload=create_payload,
        )

    preview_items = [
        OutfitClothItemRead(
            cloth=ClothRead.model_validate(clothes_by_id[item.cloth_id]),
            slot_role=item.slot_role,
        )
        for item in outfit_items
        if item.cloth_id in clothes_by_id
    ]
    return OutfitRead(
        id=uuid.uuid4(),
        user_id=current_user.id,
        name=create_payload.name,
        description=create_payload.description,
        occasion=create_payload.occasion,
        weather=create_payload.weather,
        ai_reasoning=create_payload.ai_reasoning,
        is_ai_generated=True,
        created_at=datetime.now(timezone.utc),
        items=preview_items,
    )


@router.post(
    "/consult",
    response_model=OutfitRead,
    status_code=status.HTTP_201_CREATED,
)
def consult_ai_stylist(
    payload: AIOutfitConsultRequest,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitRead:
    """
    Consult the AI Stylist to generate a single cohesive outfit.
    """
    statement = select(Cloth).where(Cloth.user_id == current_user.id)
    if payload.only_clean:
        statement = statement.where(
            (Cloth.is_clean == True) | col(Cloth.id).in_(payload.must_include_cloth_ids)  # noqa: E712
        )
    user_clothes = list(session.exec(statement).all())
    clothes_by_id = {c.id: c for c in user_clothes}

    proposal = generate_outfit_recommendation(
        user_clothes=user_clothes,
        user_prompt=payload.prompt,
        occasion=payload.occasion,
        weather=payload.weather,
        must_include_cloth_ids=payload.must_include_cloth_ids,
        language=payload.language,
    )

    return _proposal_to_outfit_read(
        proposal=proposal,
        payload=payload,
        session=session,
        current_user=current_user,
        clothes_by_id=clothes_by_id,
    )


@router.post(
    "/generate",
    response_model=List[OutfitRead],
    status_code=status.HTTP_201_CREATED,
)
def generate_ai_outfits_batch(
    payload: AIOutfitConsultRequest,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> List[OutfitRead]:
    """
    Generate 2-3 editorial outfit suggestions for the Outfit Builder lookbook view.
    """
    statement = select(Cloth).where(Cloth.user_id == current_user.id)
    if payload.only_clean:
        statement = statement.where(
            (Cloth.is_clean == True) | col(Cloth.id).in_(payload.must_include_cloth_ids)  # noqa: E712
        )
    user_clothes = list(session.exec(statement).all())
    clothes_by_id = {c.id: c for c in user_clothes}

    proposals = generate_outfit_recommendations_batch(
        user_clothes=user_clothes,
        user_prompt=payload.prompt,
        occasion=payload.occasion,
        weather=payload.weather,
        must_include_cloth_ids=payload.must_include_cloth_ids,
        count=payload.count,
        language=payload.language,
    )

    return [
        _proposal_to_outfit_read(
            proposal=prop,
            payload=payload,
            session=session,
            current_user=current_user,
            clothes_by_id=clothes_by_id,
        )
        for prop in proposals
    ]


@router.post(
    "",
    response_model=OutfitRead,
    status_code=status.HTTP_201_CREATED,
)
def create_outfit(
    payload: OutfitCreate,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitRead:
    return _persist_outfit(
        session=session,
        user_id=current_user.id,
        payload=payload,
    )


@router.get("", response_model=List[OutfitRead])
def list_outfits(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> List[OutfitRead]:
    outfits = session.exec(
        select(Outfit)
        .where(Outfit.user_id == current_user.id)
        .order_by(col(Outfit.created_at).desc())
    ).all()
    return [_build_outfit_read(session, o) for o in outfits]


@router.get("/{outfit_id}", response_model=OutfitRead)
def get_outfit(
    outfit_id: uuid.UUID,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitRead:
    outfit = session.exec(
        select(Outfit).where(
            Outfit.id == outfit_id,
            Outfit.user_id == current_user.id,
        )
    ).first()
    if not outfit:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Outfit not found.",
        )
    return _build_outfit_read(session, outfit)


@router.delete("/{outfit_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_outfit(
    outfit_id: uuid.UUID,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    outfit = session.exec(
        select(Outfit).where(
            Outfit.id == outfit_id,
            Outfit.user_id == current_user.id,
        )
    ).first()
    if not outfit:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Outfit not found.",
        )
    session.delete(outfit)
    session.commit()
