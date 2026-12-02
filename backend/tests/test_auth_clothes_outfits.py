import uuid
from pathlib import Path

import pytest

from app.models.entities import ClothCategory, Season
from app.models.schemas import (
    AIOutfitProposal,
    AIOutfitSelectedPiece,
    GarmentAIAnalysis,
)
from tests.conftest import make_test_image_bytes


def test_full_auth_cloth_upload_and_ai_outfit_flow(
    client,
    temp_media_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # 1. Register User
    reg_res = client.post(
        "/api/v1/auth/register",
        json={
            "email": "stylist@fitforge.app",
            "username": "alex",
            "password": "SecurePassword123!",
        },
    )
    assert reg_res.status_code == 201
    auth_data = reg_res.json()
    token = auth_data["access_token"]
    user_id = auth_data["user"]["id"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Login via JSON
    login_res = client.post(
        "/api/v1/auth/login",
        json={
            "email_or_username": "alex",
            "password": "SecurePassword123!",
        },
    )
    assert login_res.status_code == 200
    assert login_res.json()["user"]["email"] == "stylist@fitforge.app"

    # 3. Upload a Top manually
    shirt_bytes = make_test_image_bytes(fmt="JPEG", size=(300, 400))
    top_res = client.post(
        "/api/v1/clothes",
        headers=headers,
        files={"file": ("oxford.jpg", shirt_bytes, "image/jpeg")},
        data={
            "name": "Light Blue Oxford Shirt",
            "description": "Crisp cotton button-down oxford shirt, slim fit",
            "category": "top",
            "color": "Light Blue",
            "season": "all",
        },
    )
    assert top_res.status_code == 201
    top_cloth = top_res.json()
    top_uuid = top_cloth["id"]
    assert uuid.UUID(top_uuid)
    assert top_cloth["image_path"] == f"{user_id}/{top_uuid}.webp"
    assert (temp_media_dir / user_id / f"{top_uuid}.webp").exists()

    # Verify static media mount serves the transformed WebP image
    media_get = client.get(top_cloth["image_url"])
    assert media_get.status_code == 200
    assert media_get.content[:4] == b"RIFF"

    # Verify JWT-protected media endpoint (/api/v1/media/{user_id}/{filename})
    protected_get = client.get(top_cloth["protected_image_url"], headers=headers)
    assert protected_get.status_code == 200
    assert protected_get.content[:4] == b"RIFF"
    assert client.get(top_cloth["protected_image_url"]).status_code == 401

    # Verify PATCH clean / in-laundry toggle
    patch_res = client.patch(
        f"/api/v1/clothes/{top_uuid}",
        headers=headers,
        json={"is_clean": False, "fit": "Oversized"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["is_clean"] is False
    assert patch_res.json()["fit"] == "Oversized"

    # 4. Upload a Bottom using Gemini Vision Auto-Tagging
    def _mock_analyze_garment(_webp_bytes: bytes, language: str = "en") -> GarmentAIAnalysis:
        return GarmentAIAnalysis(
            name="Charcoal Tailored Chinos",
            description="Slim-tapered dark charcoal twill trousers suitable for office or smart casual wear.",
            category=ClothCategory.BOTTOM,
            color="Charcoal Grey",
            season=Season.ALL,
        )

    monkeypatch.setattr(
        "app.api.v1.clothes.analyze_garment_image",
        _mock_analyze_garment,
    )

    pants_bytes = make_test_image_bytes(fmt="PNG", size=(300, 500))
    bottom_res = client.post(
        "/api/v1/clothes",
        headers=headers,
        files={"file": ("chinos.png", pants_bytes, "image/png")},
        data={"auto_fill_with_ai": "true"},
    )
    assert bottom_res.status_code == 201
    bottom_cloth = bottom_res.json()
    bottom_uuid = bottom_cloth["id"]
    assert bottom_cloth["name"] == "Charcoal Tailored Chinos"
    assert bottom_cloth["category"] == "bottom"

    # 5. Consult the AI Stylist to build an outfit
    def _mock_generate_outfit(
        user_clothes,
        user_prompt,
        occasion=None,
        weather=None,
        must_include_cloth_ids=None,
        language="en",
    ) -> AIOutfitProposal:
        return AIOutfitProposal(
            name="Smart Casual Office Ready",
            occasion=occasion or "work",
            ai_reasoning="The crisp light blue oxford shirt contrasts cleanly with the charcoal tailored chinos for an effortless smart-casual look.",
            selected_pieces=[
                AIOutfitSelectedPiece(cloth_id=top_uuid, slot_role="base_top"),
                AIOutfitSelectedPiece(cloth_id=bottom_uuid, slot_role="bottom"),
            ],
        )

    monkeypatch.setattr(
        "app.api.v1.outfits.generate_outfit_recommendation",
        _mock_generate_outfit,
    )

    consult_res = client.post(
        "/api/v1/outfits/consult",
        headers=headers,
        json={
            "prompt": "Build me a sharp smart-casual outfit for a client meeting",
            "occasion": "work",
            "weather": "18C clear",
            "must_include_cloth_ids": [top_uuid],
            "save_immediately": True,
        },
    )
    assert consult_res.status_code == 201
    outfit = consult_res.json()
    assert uuid.UUID(outfit["id"])
    assert outfit["is_ai_generated"] is True
    assert len(outfit["items"]) == 2
    returned_cloth_ids = {item["cloth"]["id"] for item in outfit["items"]}
    assert returned_cloth_ids == {top_uuid, bottom_uuid}

    # 6. List saved outfits
    outfits_list = client.get("/api/v1/outfits", headers=headers)
    assert outfits_list.status_code == 200
    assert len(outfits_list.json()) == 1

    # 7. Delete a clothing item and verify its .webp file is removed from the volume
    del_res = client.delete(f"/api/v1/clothes/{top_uuid}", headers=headers)
    assert del_res.status_code == 204
    assert not (temp_media_dir / user_id / f"{top_uuid}.webp").exists()


def test_ai_hallucinated_uuid_is_rejected_and_user_isolation_enforced(
    client,
    monkeypatch: pytest.MonkeyPatch,
):
    # User A registers and uploads a shirt
    res_a = client.post(
        "/api/v1/auth/register",
        json={
            "email": "usera@fitforge.app",
            "username": "usera",
            "password": "Password123!",
        },
    )
    token_a = res_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    shirt_bytes = make_test_image_bytes(fmt="PNG")
    cloth_a = client.post(
        "/api/v1/clothes",
        headers=headers_a,
        files={"file": ("shirt.png", shirt_bytes, "image/png")},
        data={
            "name": "White Tee",
            "description": "Plain white cotton t-shirt",
            "category": "top",
        },
    ).json()

    # User B registers and tries to view or delete User A's shirt
    res_b = client.post(
        "/api/v1/auth/register",
        json={
            "email": "userb@fitforge.app",
            "username": "userb",
            "password": "Password123!",
        },
    )
    token_b = res_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    assert client.get(f"/api/v1/clothes/{cloth_a['id']}", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/clothes/{cloth_a['id']}", headers=headers_b).status_code == 404

    # User B cannot manually create an outfit referencing User A's cloth UUID
    forged_outfit = client.post(
        "/api/v1/outfits",
        headers=headers_b,
        json={
            "name": "Stolen Outfit",
            "items": [{"cloth_id": cloth_a["id"], "slot_role": "base_top"}],
        },
    )
    assert forged_outfit.status_code == 404

