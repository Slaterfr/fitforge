from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlmodel import Session, or_, select

from app.core.security import (
    create_access_token,
    get_current_user,
    get_password_hash,
    verify_password,
)
from app.db.session import get_session
from app.models.entities import User
from app.models.schemas import TokenResponse, UserCreate, UserLogin, UserRead

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _authenticate_user(
    session: Session,
    email_or_username: str,
    password: str,
) -> User:
    identifier = email_or_username.strip()
    statement = select(User).where(
        or_(
            User.email == identifier.lower(),
            User.username == identifier,
        )
    )
    user = session.exec(statement).first()
    if not user or not verify_password(password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email/username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )
    return user


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    payload: UserCreate,
    session: Annotated[Session, Depends(get_session)],
) -> TokenResponse:
    normalized_email = payload.email.lower().strip()
    clean_username = payload.username.strip()

    existing = session.exec(
        select(User).where(
            or_(
                User.email == normalized_email,
                User.username == clean_username,
            )
        )
    ).first()

    if existing:
        if existing.email == normalized_email:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This username is already taken.",
        )

    user = User(
        email=normalized_email,
        username=clean_username,
        hashed_password=get_password_hash(payload.password),
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    token = create_access_token(subject=user.id)
    return TokenResponse(
        access_token=token,
        user=UserRead.model_validate(user),
    )


@router.post("/login", response_model=TokenResponse)
def login_json(
    payload: UserLogin,
    session: Annotated[Session, Depends(get_session)],
) -> TokenResponse:
    user = _authenticate_user(
        session=session,
        email_or_username=payload.email_or_username,
        password=payload.password,
    )
    token = create_access_token(subject=user.id)
    return TokenResponse(
        access_token=token,
        user=UserRead.model_validate(user),
    )


@router.post("/login/form", include_in_schema=False)
def login_oauth2_form(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    session: Annotated[Session, Depends(get_session)],
) -> dict:
    """OAuth2 form-compatible login endpoint for Swagger UI Authorize modal."""
    user = _authenticate_user(
        session=session,
        email_or_username=form_data.username,
        password=form_data.password,
    )
    token = create_access_token(subject=user.id)
    return {"access_token": token, "token_type": "bearer"}


@router.get("/me", response_model=UserRead)
def get_me(
    current_user: Annotated[User, Depends(get_current_user)],
) -> UserRead:
    return UserRead.model_validate(current_user)
