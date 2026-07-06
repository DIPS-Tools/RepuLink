from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm

from app.api.deps import CurrentUser
from app.core.config import settings
from app.models import Token, UserPublic

router = APIRouter(tags=["login"])


@router.post("/login/access-token")
def login_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> Token:
    """
    Keycloak password-grant login, get an access token for future requests
    """
    form_payload = {
        "client_id": settings.KEYCLOAK_CLIENT_ID,
        "grant_type": "password",
        "scope": "openid profile email",
        "username": form_data.username,
        "password": form_data.password,
    }
    if settings.KEYCLOAK_CLIENT_SECRET:
        form_payload["client_secret"] = settings.KEYCLOAK_CLIENT_SECRET

    try:
        response = httpx.post(settings.KEYCLOAK_TOKEN_URL, data=form_payload, timeout=15.0)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Login service is unavailable") from exc

    if response.status_code != 200:
        raise HTTPException(status_code=400, detail="Incorrect email or password")

    token_data = response.json()
    return Token(access_token=token_data["access_token"])


@router.post("/login/test-token", response_model=UserPublic)
def test_token(current_user: CurrentUser) -> Any:
    """
    Test access token
    """
    return current_user
