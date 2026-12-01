import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from sqlmodel import Field, Relationship, SQLModel


class ClothCategory(str, Enum):
    TOP = "top"
    BOTTOM = "bottom"
    OUTERWEAR = "outerwear"
    ONE_PIECE = "one_piece"
    FOOTWEAR = "footwear"
    ACCESSORY = "accessory"


class Season(str, Enum):
    ALL = "all"
    SPRING_FALL = "spring_fall"
    SUMMER = "summer"
    WINTER = "winter"


class OutfitClothLink(SQLModel, table=True):
    __tablename__ = "outfit_cloth_link"

    outfit_id: uuid.UUID = Field(
        foreign_key="outfit.id",
        primary_key=True,
        ondelete="CASCADE",
    )
    cloth_id: uuid.UUID = Field(
        foreign_key="cloth.id",
        primary_key=True,
        ondelete="CASCADE",
    )
    slot_role: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Role of this piece in the outfit (e.g., base_top, outer_layer, bottom, footwear, accessory)",
    )


class User(SQLModel, table=True):
    __tablename__ = "user"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        index=True,
    )
    email: str = Field(unique=True, index=True, max_length=255)
    username: str = Field(unique=True, index=True, max_length=100)
    hashed_password: str = Field(max_length=255)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    clothes: List["Cloth"] = Relationship(
        back_populates="owner",
        cascade_delete=True,
    )
    outfits: List["Outfit"] = Relationship(
        back_populates="owner",
        cascade_delete=True,
    )


class Cloth(SQLModel, table=True):
    __tablename__ = "cloth"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        index=True,
    )
    user_id: uuid.UUID = Field(
        foreign_key="user.id",
        index=True,
        ondelete="CASCADE",
    )

    name: str = Field(max_length=150)
    description: str = Field(max_length=1000)
    category: ClothCategory = Field(default=ClothCategory.TOP, index=True)
    subcategory: Optional[str] = Field(default=None, max_length=100)
    color: Optional[str] = Field(default=None, max_length=50)
    fit: Optional[str] = Field(default="Regular", max_length=60)
    styles: Optional[str] = Field(default=None, max_length=250)  # Comma-separated style tags
    weather: Optional[str] = Field(default="Mild / Breezy", max_length=100)
    season: Season = Field(default=Season.ALL, index=True)

    # Relative path inside the mounted Docker volume, e.g., "{user_id}/{cloth_id}.webp"
    image_path: str = Field(max_length=500)
    is_clean: bool = Field(default=True, index=True)
    is_favorite: bool = Field(default=False)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    owner: Optional[User] = Relationship(back_populates="clothes")
    outfits: List["Outfit"] = Relationship(
        back_populates="clothes",
        link_model=OutfitClothLink,
    )


class Outfit(SQLModel, table=True):
    __tablename__ = "outfit"

    id: uuid.UUID = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        index=True,
    )
    user_id: uuid.UUID = Field(
        foreign_key="user.id",
        index=True,
        ondelete="CASCADE",
    )

    name: str = Field(max_length=150)
    description: Optional[str] = Field(default=None, max_length=1000)
    occasion: Optional[str] = Field(default=None, max_length=100)
    weather: Optional[str] = Field(default=None, max_length=100)
    ai_reasoning: Optional[str] = Field(default=None, max_length=2500)
    is_ai_generated: bool = Field(default=False)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    owner: Optional[User] = Relationship(back_populates="outfits")
    clothes: List[Cloth] = Relationship(
        back_populates="outfits",
        link_model=OutfitClothLink,
    )
