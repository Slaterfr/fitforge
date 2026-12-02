import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, computed_field

from app.core.config import config
from app.models.entities import ClothCategory, Season


# ---------------------------------------------------------------------------
# Auth & User Schemas
# ---------------------------------------------------------------------------
class UserCreate(BaseModel):
    email: EmailStr
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)


class UserLogin(BaseModel):
    email_or_username: str
    password: str


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: EmailStr
    username: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserRead


# ---------------------------------------------------------------------------
# Cloth Schemas
# ---------------------------------------------------------------------------
class ClothUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    description: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    category: Optional[ClothCategory] = None
    subcategory: Optional[str] = Field(default=None, max_length=100)
    color: Optional[str] = Field(default=None, max_length=50)
    fit: Optional[str] = Field(default=None, max_length=60)
    styles: Optional[List[str] | str] = None
    weather: Optional[str] = Field(default=None, max_length=100)
    season: Optional[Season] = None
    is_clean: Optional[bool] = None
    is_favorite: Optional[bool] = None


class ClothRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    description: str
    category: ClothCategory
    subcategory: Optional[str] = None
    color: Optional[str] = None
    fit: Optional[str] = "Regular"
    styles: Optional[str] = None
    weather: Optional[str] = "Mild / Breezy"
    season: Season
    image_path: str
    is_clean: bool = True
    is_favorite: bool = False
    created_at: datetime

    @computed_field
    @property
    def primary_color(self) -> Optional[str]:
        return self.color

    @computed_field
    @property
    def style_list(self) -> List[str]:
        if not self.styles:
            return []
        return [s.strip() for s in self.styles.split(",") if s.strip()]

    @computed_field
    @property
    def image_url(self) -> str:
        clean_path = self.image_path.lstrip("/")
        return f"{config.MEDIA_URL_PREFIX}/{clean_path}"

    @computed_field
    @property
    def protected_image_url(self) -> str:
        clean_path = self.image_path.lstrip("/")
        return f"{config.API_V1_STR}/media/{clean_path}"


# ---------------------------------------------------------------------------
# Gemini Vision Auto-Tagging Schema
# ---------------------------------------------------------------------------
class GarmentAIAnalysis(BaseModel):
    name: str = Field(
        description="Concise, editorial title of the clothing item, e.g. 'Charcoal Merino Crewneck'."
    )
    description: str = Field(
        description="Detailed visual description of fit, fabric texture, pattern, cut, formality, and styling characteristics."
    )
    category: ClothCategory = Field(
        description="Primary wardrobe category of the garment."
    )
    subcategory: str = Field(
        default="Essential",
        description="Specific garment type, e.g. 'Oxford Shirt', 'Wide-Leg Trousers', 'Bomber Jacket', 'Leather Loafers'.",
    )
    color: str = Field(
        description="Primary dominant color, e.g. 'Charcoal Gray', 'Alabaster White', 'Olive Green', 'Navy Blue'."
    )
    fit: str = Field(
        default="Regular",
        description="Silhouette or fit of the item: 'Slim', 'Regular', 'Relaxed', 'Oversized', 'Tailored', or 'Cropped'.",
    )
    styles: List[str] = Field(
        default_factory=lambda: ["Minimalist", "Casual"],
        description="1 to 3 editorial style tags, e.g. ['Minimalist', 'Smart Casual', 'Streetwear', 'Workwear'].",
    )
    weather: str = Field(
        default="Mild / Breezy",
        description="Best weather condition: 'Warm', 'Mild / Breezy', 'Cold', or 'Rainy'.",
    )
    season: Season = Field(
        default=Season.ALL,
        description="Most appropriate season for wearing this item.",
    )


# ---------------------------------------------------------------------------
# Outfit & AI Stylist Schemas
# ---------------------------------------------------------------------------
class OutfitItemInput(BaseModel):
    cloth_id: uuid.UUID = Field(
        description="UUID of the clothing item from the user's wardrobe."
    )
    slot_role: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Role of the garment in this outfit (e.g., base_top, outer_layer, bottom, footwear, accessory).",
    )


class OutfitCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: Optional[str] = Field(default=None, max_length=1000)
    occasion: Optional[str] = Field(default=None, max_length=100)
    weather: Optional[str] = Field(default=None, max_length=100)
    ai_reasoning: Optional[str] = Field(default=None, max_length=2500)
    is_ai_generated: bool = False
    items: List[OutfitItemInput] = Field(min_length=1)


class OutfitClothItemRead(BaseModel):
    cloth: ClothRead
    slot_role: Optional[str] = None


class OutfitRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    description: Optional[str] = None
    occasion: Optional[str] = None
    weather: Optional[str] = None
    ai_reasoning: Optional[str] = None
    is_ai_generated: bool
    created_at: datetime
    items: List[OutfitClothItemRead] = []


class AIOutfitConsultRequest(BaseModel):
    prompt: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional custom prompt or styling notes.",
    )
    occasion: Optional[str] = Field(default="Casual / Street", max_length=100)
    weather: Optional[str] = Field(default="Mild / Breezy", max_length=100)
    must_include_cloth_ids: List[uuid.UUID] = Field(
        default_factory=list,
        description="Optional list of specific Cloth UUIDs (e.g. Anchor Piece) the user wants included.",
    )
    count: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Number of distinct outfit variations to generate (1 to 3).",
    )
    only_clean: bool = Field(
        default=True,
        description="If True, only selects clothes that are currently marked as Clean / Available.",
    )
    save_immediately: bool = Field(
        default=True,
        description="If True, immediately saves the generated outfit(s) into the database.",
    )
    language: str = Field(
        default="en",
        max_length=10,
        description="Target output language code ('en' or 'es').",
    )


class AITranslateRequest(BaseModel):
    texts: List[str] = Field(min_length=1, max_length=30)
    target_language: str = Field(default="es", max_length=10)


class AITranslateResponse(BaseModel):
    translations: List[str] = Field(
        description="Translated strings in the exact same order and length as the input texts."
    )


class AIOutfitSelectedPiece(BaseModel):
    cloth_id: str = Field(
        description="Exact UUID string of the chosen garment from the provided wardrobe catalog."
    )
    slot_role: str = Field(
        description="Where this garment sits in the outfit: 'base_top', 'mid_layer', 'outerwear', 'bottom', 'one_piece', 'footwear', or 'accessory'."
    )


class AIOutfitProposal(BaseModel):
    name: str = Field(
        description="A stylish, editorial lookbook title for the recommended outfit."
    )
    occasion: str = Field(
        description="The occasion or setting this outfit suits best."
    )
    ai_reasoning: str = Field(
        description="Concise editorial styling note explaining why these specific pieces, silhouettes, colors, and textures work harmoniously together."
    )
    selected_pieces: List[AIOutfitSelectedPiece] = Field(
        description="List of garments selected from the user's closet to form a complete, cohesive outfit."
    )


class AIOutfitBatchProposal(BaseModel):
    outfits: List[AIOutfitProposal] = Field(
        description="2 to 3 distinct, cohesive outfit suggestions assembled from the user's wardrobe."
    )
