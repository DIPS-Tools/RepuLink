from typing import Any

import httpx
from fastapi import HTTPException

from app.core.config import settings


def _detail_from_response(response: httpx.Response, fallback: str) -> str:
    try:
        return response.json().get("detail", fallback)
    except ValueError:
        return fallback


def register(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a Keycloak user + Mongo profile via the remote User Management Service."""
    url = f"{settings.USER_MANAGEMENT_API_URL}/user/register"
    try:
        response = httpx.post(
            url,
            params={"master_password_input": settings.USER_MANAGEMENT_MASTER_PASSWORD},
            json=payload,
            timeout=20.0,
        )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="User management service is unavailable") from exc

    if response.status_code not in (200, 201):
        raise HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=_detail_from_response(response, "Registration failed"),
        )
    return response.json()


def get_user_details(*, user_email: str, bearer_token: str | None = None) -> dict[str, Any] | None:
    """Exact lookup of a user profile by email via the remote User Management
    Service, used to find Keycloak/DIPS accounts that have never logged into
    RepuLink yet. Returns None if no such user exists remotely."""
    url = f"{settings.USER_MANAGEMENT_API_URL}/user/details/"
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    try:
        response = httpx.get(url, params={"user_email": user_email}, headers=headers, timeout=10.0)
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="User management service is unavailable") from exc

    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=_detail_from_response(response, "User lookup failed"),
        )
    return response.json()


def update_user_details(
    *, bearer_token: str, username_email: str, fields: dict[str, Any]
) -> dict[str, Any]:
    """Update a user's own profile details (organization, address, etc., set at
    signup), identified by the caller's Keycloak bearer token. Only non-null
    entries in `fields` are sent."""
    url = f"{settings.USER_MANAGEMENT_API_URL}/user/update-details"
    try:
        response = httpx.put(
            url,
            params={"user_email": username_email},
            json=fields,
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=15.0,
        )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="User management service is unavailable") from exc

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=_detail_from_response(response, "Profile update failed"),
        )
    return response.json()


def update_password(*, bearer_token: str, username_email: str, new_password: str) -> dict[str, Any]:
    """Reset a user's own password, identified by the caller's Keycloak bearer token."""
    url = f"{settings.USER_MANAGEMENT_API_URL}/user/update-password"
    try:
        response = httpx.put(
            url,
            json={"username_email": username_email, "password": new_password},
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=15.0,
        )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="User management service is unavailable") from exc

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code if response.status_code < 500 else 502,
            detail=_detail_from_response(response, "Password update failed"),
        )
    return response.json()
