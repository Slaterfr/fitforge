from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.v1 import ai, auth, clothes, media, outfits
from app.core.config import config
from app.db.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure media volume root directory exists and DB tables are initialized
    config.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=config.PROJECT_NAME,
        version="1.0.0",
        description="FitForge API — Digital Wardrobe & Gemini AI Personal Outfit Stylist",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Ensure media root exists before mounting StaticFiles
    config.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    app.mount(
        config.MEDIA_URL_PREFIX,
        StaticFiles(directory=str(config.MEDIA_ROOT)),
        name="media",
    )

    app.include_router(auth.router, prefix=config.API_V1_STR)
    app.include_router(clothes.router, prefix=config.API_V1_STR)
    app.include_router(outfits.router, prefix=config.API_V1_STR)
    app.include_router(media.router, prefix=config.API_V1_STR)
    app.include_router(ai.router, prefix=config.API_V1_STR)

    @app.get("/health", tags=["Health"])
    def health_check() -> dict:
        return {"status": "everything good!!", "service": config.PROJECT_NAME}

    return app


app = create_app()
