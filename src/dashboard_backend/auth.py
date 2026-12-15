"""JWT authentication and bcrypt password hashing for the dashboard API."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.risk_assessment.models import UserAccountRecord

ALGORITHM = "HS256"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_jwt_secret() -> str:
    """Return JWT signing secret from environment (with dev fallback)."""
    return (
        os.getenv("JWT_SECRET_KEY", "").strip()
        or "dev-only-weather-anomaly-jwt-secret-change-in-prod"
    )


def get_jwt_expire_minutes() -> int:
    return max(15, int(os.getenv("JWT_EXPIRE_MINUTES", "480")))


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plaintext password against stored bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except ValueError:
        return False


def create_access_token(username: str, role: str) -> str:
    """Mint a signed HS256 JWT token with expiration."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=get_jwt_expire_minutes())).timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Decode and validate JWT token or raise 401 Unauthorized."""
    try:
        return jwt.decode(token, get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def ensure_default_admin_user(session: Session) -> UserAccountRecord:
    """Seed the configurable default operator account if no users exist."""
    username = os.getenv("DASHBOARD_ADMIN_USER", "admin").strip() or "admin"
    password = (
        os.getenv("DASHBOARD_ADMIN_PASSWORD", "WeatherAdmin@2026").strip()
        or "WeatherAdmin@2026"
    )
    existing = session.execute(
        select(UserAccountRecord).where(UserAccountRecord.username == username)
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    user = UserAccountRecord(
        username=username,
        full_name="Lead Meteorology Analyst",
        role="admin",
        hashed_password=hash_password(password),
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def authenticate_user(
    session: Session, username: str, password: str
) -> UserAccountRecord | None:
    user = session.execute(
        select(UserAccountRecord).where(UserAccountRecord.username == username)
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def make_current_user_dependency(get_db):
    """Build FastAPI dependency resolving the authenticated UserAccountRecord."""

    def get_current_user(
        token: str = Depends(oauth2_scheme),
        db: Session = Depends(get_db),
    ) -> UserAccountRecord:
        payload = decode_access_token(token)
        username = payload.get("sub")
        if not username:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token missing subject.",
            )
        user = db.execute(
            select(UserAccountRecord).where(UserAccountRecord.username == username)
        ).scalar_one_or_none()
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account inactive or not found.",
            )
        return user

    return get_current_user
