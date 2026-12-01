import base64
import json
import uuid
from typing import List, Optional

from fastapi import HTTPException, status
from google import genai

from app.core.config import config
from app.models.entities import Cloth
from app.models.schemas import (
    AIOutfitBatchProposal,
    AIOutfitProposal,
    AIOutfitSelectedPiece,
    GarmentAIAnalysis,
)


def get_gemini_client() -> genai.Client:
    if not config.GEMINI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is not configured on the server.",
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def analyze_garment_image(webp_bytes: bytes) -> GarmentAIAnalysis:
    """
    Use Gemini Vision (Interactions API with gemini-4-hydrogen) to inspect a garment
    image and return structured metadata: name, description, category, subcategory,
    color, fit, styles, weather, and season.
    """
    client = get_gemini_client()
    image_b64 = base64.b64encode(webp_bytes).decode("utf-8")

    prompt = (
        "Analyze this piece of clothing or fashion item for a minimalist editorial digital wardrobe app. "
        "Provide a concise editorial name, a rich visual description (fabric texture, cut, fit, pattern, "
        "formality, and styling versatility), its primary category, specific subcategory, dominant color, "
        "fit ('Slim', 'Regular', 'Relaxed', 'Oversized', 'Tailored', or 'Cropped'), 1-3 style tags, "
        "ideal weather ('Warm', 'Mild / Breezy', 'Cold', or 'Rainy'), and season."
    )

    try:
        interaction = client.interactions.create(
            model=config.GEMINI_MODEL,
            system_instruction=(
                "You are an expert fashion archivist and editorial lookbook stylist. "
                "Identify clothing attributes accurately from photos and output valid JSON matching the schema."
            ),
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": image_b64,
                    "mime_type": "image/webp",
                },
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": GarmentAIAnalysis.model_json_schema(),
            },
        )
        if not interaction.output_text:
            raise ValueError("Gemini returned an empty response for garment analysis.")
        return GarmentAIAnalysis.model_validate_json(interaction.output_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI garment analysis failed: {exc}",
        ) from exc


def _validate_proposal_pieces(
    proposal: AIOutfitProposal,
    clothes_by_id: dict[str, Cloth],
    must_include_strs: List[str],
) -> AIOutfitProposal:
    validated_pieces: List[AIOutfitSelectedPiece] = []
    seen_ids: set[str] = set()

    for piece in proposal.selected_pieces:
        normalized_id = piece.cloth_id.strip()
        if normalized_id not in clothes_by_id:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"AI selected an invalid cloth UUID '{normalized_id}' not present in user's wardrobe.",
            )
        if normalized_id not in seen_ids:
            seen_ids.add(normalized_id)
            validated_pieces.append(
                AIOutfitSelectedPiece(
                    cloth_id=normalized_id,
                    slot_role=piece.slot_role,
                )
            )

    for req_id in must_include_strs:
        if req_id not in seen_ids:
            req_cloth = clothes_by_id[req_id]
            validated_pieces.append(
                AIOutfitSelectedPiece(
                    cloth_id=req_id,
                    slot_role=req_cloth.category.value,
                )
            )
            seen_ids.add(req_id)

    if not validated_pieces:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI did not select any valid clothing items from your wardrobe.",
        )

    proposal.selected_pieces = validated_pieces
    return proposal


def _build_wardrobe_context(
    user_clothes: List[Cloth],
    user_prompt: Optional[str],
    occasion: Optional[str],
    weather: Optional[str],
    must_include_cloth_ids: Optional[List[uuid.UUID]],
) -> tuple[dict[str, Cloth], List[str], str]:
    if not user_clothes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Your wardrobe is empty (or no clean items match). Upload or mark clothes as clean before consulting the AI stylist.",
        )

    clothes_by_id = {str(cloth.id): cloth for cloth in user_clothes}
    must_include_strs = [str(cid) for cid in (must_include_cloth_ids or [])]

    for required_id in must_include_strs:
        if required_id not in clothes_by_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Requested anchor cloth_id '{required_id}' was not found among available clothes.",
            )

    wardrobe_catalog = [
        {
            "cloth_id": str(cloth.id),
            "name": cloth.name,
            "category": cloth.category.value,
            "subcategory": cloth.subcategory or "",
            "color": cloth.color or "unspecified",
            "fit": cloth.fit or "Regular",
            "styles": cloth.styles or "",
            "weather": cloth.weather or "",
            "season": cloth.season.value,
            "description": cloth.description,
            "is_favorite": cloth.is_favorite,
        }
        for cloth in user_clothes
    ]

    context_lines = []
    if user_prompt:
        context_lines.append(f"User Styling Request: {user_prompt}")
    if occasion:
        context_lines.append(f"Target Occasion: {occasion}")
    if weather:
        context_lines.append(f"Weather / Conditions: {weather}")
    if must_include_strs:
        context_lines.append(
            f"Mandatory Anchor Cloth UUIDs that MUST be included in every outfit: {json.dumps(must_include_strs)}"
        )

    full_input = (
        "\n".join(context_lines)
        + "\n\nAvailable Wardrobe Catalog (JSON):\n"
        + json.dumps(wardrobe_catalog, indent=2)
    )
    return clothes_by_id, must_include_strs, full_input


def generate_outfit_recommendation(
    user_clothes: List[Cloth],
    user_prompt: Optional[str] = None,
    occasion: Optional[str] = None,
    weather: Optional[str] = None,
    must_include_cloth_ids: Optional[List[uuid.UUID]] = None,
) -> AIOutfitProposal:
    """
    Single outfit recommendation (used by /api/v1/outfits/consult).
    """
    clothes_by_id, must_include_strs, full_input = _build_wardrobe_context(
        user_clothes=user_clothes,
        user_prompt=user_prompt or f"Build a {occasion or 'stylish'} outfit for {weather or 'mild'} weather.",
        occasion=occasion,
        weather=weather,
        must_include_cloth_ids=must_include_cloth_ids,
    )

    system_instruction = (
        "You are FitForge AI, an editorial personal fashion stylist. "
        "Carefully examine the user's available wardrobe catalog and build a cohesive, wearable, "
        "and stylish outfit tailored to their request, occasion, and weather.\n"
        "Rules:\n"
        "1. You MUST ONLY select items using exact 'cloth_id' UUIDs from the provided wardrobe catalog.\n"
        "2. Assemble a complete outfit from available categories (e.g., top + bottom, or one_piece, plus "
        "outerwear/footwear/accessories if available and appropriate).\n"
        "3. If mandatory cloth UUIDs were specified, you MUST include all of them in 'selected_pieces'.\n"
        "4. Assign a clear 'slot_role' to each selected item ('base_top', 'mid_layer', 'outerwear', "
        "'bottom', 'one_piece', 'footwear', 'accessory').\n"
        "5. Provide concise, editorial 'ai_reasoning' explaining why the color palette, silhouettes, and textures complement each other."
    )

    client = get_gemini_client()

    try:
        interaction = client.interactions.create(
            model=config.GEMINI_MODEL,
            system_instruction=system_instruction,
            input=full_input,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": AIOutfitProposal.model_json_schema(),
            },
        )
        if not interaction.output_text:
            raise ValueError("Gemini returned an empty response for outfit consultation.")
        proposal = AIOutfitProposal.model_validate_json(interaction.output_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI stylist consultation failed: {exc}",
        ) from exc

    return _validate_proposal_pieces(proposal, clothes_by_id, must_include_strs)


def generate_outfit_recommendations_batch(
    user_clothes: List[Cloth],
    user_prompt: Optional[str] = None,
    occasion: Optional[str] = None,
    weather: Optional[str] = None,
    must_include_cloth_ids: Optional[List[uuid.UUID]] = None,
    count: int = 2,
) -> List[AIOutfitProposal]:
    """
    Generate 2 to 3 editorial lookbook outfit suggestions in a single structured call.
    """
    clothes_by_id, must_include_strs, full_input = _build_wardrobe_context(
        user_clothes=user_clothes,
        user_prompt=user_prompt or f"Curate {count} distinct editorial lookbook outfits.",
        occasion=occasion,
        weather=weather,
        must_include_cloth_ids=must_include_cloth_ids,
    )

    system_instruction = (
        f"You are FitForge AI, a minimalist editorial fashion director (inspired by COS, Acloset, Whering). "
        f"Examine the user's wardrobe catalog and curate up to {count} distinct, cohesive outfit variations "
        f"tailored to the target occasion and weather.\n"
        "Rules:\n"
        "1. You MUST ONLY select items using exact 'cloth_id' UUIDs from the provided wardrobe catalog.\n"
        "2. Give each outfit an evocative editorial title (e.g., 'Monochrome Structure', 'Relaxed Autumn Layering').\n"
        "3. If mandatory anchor cloth UUIDs were specified, include them in EVERY outfit suggestion.\n"
        "4. Assign a clear 'slot_role' to each selected item ('base_top', 'mid_layer', 'outerwear', "
        "'bottom', 'one_piece', 'footwear', 'accessory').\n"
        "5. Provide a concise 1-2 sentence styling rationale ('ai_reasoning') focusing on proportion, silhouette, and tonal harmony."
    )

    client = get_gemini_client()

    try:
        interaction = client.interactions.create(
            model=config.GEMINI_MODEL,
            system_instruction=system_instruction,
            input=full_input,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": AIOutfitBatchProposal.model_json_schema(),
            },
        )
        if not interaction.output_text:
            raise ValueError("Gemini returned an empty response for batch outfit generation.")
        batch = AIOutfitBatchProposal.model_validate_json(interaction.output_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI stylist batch consultation failed: {exc}",
        ) from exc

    validated_list = [
        _validate_proposal_pieces(p, clothes_by_id, must_include_strs)
        for p in batch.outfits[:count]
    ]
    if not validated_list:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI did not return any valid outfit proposals.",
        )
    return validated_list
