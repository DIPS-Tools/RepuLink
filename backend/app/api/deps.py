import uuid
from collections.abc import Generator
from typing import Annotated, Any

from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlmodel import Session, select

from app.core.config import settings
from app.core.db import engine
from app.core.keycloak import claims_has_admin_role, decode_keycloak_token
from app.models import User

reusable_oauth2 = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_STR}/login/access-token"
)


def get_db() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_db)]
TokenDep = Annotated[str, Depends(reusable_oauth2)]


def _full_name_from_claims(claims: dict[str, Any]) -> str | None:
    name = (claims.get("name") or "").strip()
    if name:
        return name
    given = (claims.get("given_name") or "").strip()
    family = (claims.get("family_name") or "").strip()
    combined = " ".join(part for part in [given, family] if part)
    return combined or None


def _get_or_create_shadow_user(session: Session, claims: dict[str, Any]) -> User:
    sub = claims.get("sub")
    email = claims.get("email") or claims.get("preferred_username")
    if not sub or not email:
        raise HTTPException(status_code=401, detail="Keycloak token missing sub/email")

    user = session.exec(select(User).where(User.keycloak_sub == sub)).first()
    if user is None:
        user = session.exec(select(User).where(User.email == email)).first()

    full_name = _full_name_from_claims(claims)
    is_superuser = claims_has_admin_role(claims)

    if user is None:
        user = User(
            id=uuid.uuid4(),
            email=email,
            full_name=full_name,
            keycloak_sub=sub,
            hashed_password=None,
            is_active=True,
            is_superuser=is_superuser,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user

    changed = False
    if user.keycloak_sub != sub:
        user.keycloak_sub = sub
        changed = True
    if email and user.email != email:
        user.email = email
        changed = True
    if full_name and user.full_name != full_name:
        user.full_name = full_name
        changed = True
    if user.is_superuser != is_superuser:
        user.is_superuser = is_superuser
        changed = True
    if changed:
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


def get_current_user(session: SessionDep, token: TokenDep) -> User:
    claims = decode_keycloak_token(token)
    user = _get_or_create_shadow_user(session, claims)
    if not user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def get_current_active_superuser(current_user: CurrentUser) -> User:
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=403, detail="The user doesn't have enough privileges"
        )
    return current_user
