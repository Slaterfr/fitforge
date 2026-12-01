import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Resolve backend/.env explicitly so running uvicorn from either repo root or backend/ works
_BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BASE_DIR / ".env")


def _normalize_postgres_url(url: str) -> str:
    url = url.strip().strip('"').strip("'")
    if url.startswith("postgresql+psycopg2://"):
        return url.replace("postgresql+psycopg2://", "postgresql+psycopg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


class Config:
    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "FitForge API")
    API_V1_STR: str = os.getenv("API_V1_STR", "/api/v1")

    # Database Configuration
    DATABASE_URL: str = _normalize_postgres_url(
        os.getenv("DATABASE_URL", "")
    )

    # JWT Authentication
    JWT_SECRET_KEY: str = os.getenv(
        "JWT_SECRET_KEY",
        "dev-secret-key-replace-in-production-min-32-bytes",
    )
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", str(60 * 24 * 7))
    )

    # Media / Docker Volume Configuration
    MEDIA_ROOT: Path = Path(os.getenv("MEDIA_ROOT", "./media"))
    MEDIA_URL_PREFIX: str = os.getenv("MEDIA_URL_PREFIX", "/media")
    MAX_UPLOAD_BYTES: int = int(
        os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024))
    )

    # Gemini AI Configuration
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # CORS
    CORS_ORIGINS: str = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:3000",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [
            origin.strip()
            for origin in self.CORS_ORIGINS.split(",")
            if origin.strip()
        ]


config = Config()
