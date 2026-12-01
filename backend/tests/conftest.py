import io
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from app.core.config import config
from app.db.session import get_session
from app.main import create_app


@pytest.fixture()
def temp_media_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    media_dir = tmp_path / "media_volume"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "MEDIA_ROOT", media_dir)
    return media_dir


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(test_engine)
    with Session(test_engine) as session:
        yield session
    SQLModel.metadata.drop_all(test_engine)


@pytest.fixture()
def client(
    db_session: Session,
    temp_media_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    monkeypatch.setattr("app.main.init_db", lambda: None)
    app = create_app()

    def _override_get_session() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_session] = _override_get_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def make_test_image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (200, 100),
    color: tuple[int, int, int] = (30, 60, 120),
    exif_orientation: int | None = None,
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        # 0x0112 is the standard EXIF Orientation tag ID
        exif[0x0112] = exif_orientation
        img.save(buf, format=fmt, exif=exif.tobytes())
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()
