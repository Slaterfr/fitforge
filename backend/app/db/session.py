from collections.abc import Generator

from sqlmodel import Session, SQLModel, create_engine

from app.core.config import config

connect_args = (
    {"check_same_thread": False}
    if config.DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    config.DATABASE_URL,
    pool_pre_ping=True,
    connect_args=connect_args,
)


def init_db() -> None:
    """Create all SQLModel tables if they do not exist yet."""
    import app.models.entities  # noqa: F401

    SQLModel.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session
