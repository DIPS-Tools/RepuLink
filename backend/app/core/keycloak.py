import logging
from typing import Any

import jwt
from fastapi import HTTPException, status
from jwt import PyJWKClient

from app.core.config import settings

logger = logging.getLogger(__name__)

_jwks_clients: dict[str, PyJWKClient] = {}


def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    client = _jwks_clients.get(jwks_url)
    if client is None:
        client = PyJWKClient(jwks_url, cache_keys=True)
        _jwks_clients[jwks_url] = client
    return client


def decode_keycloak_token(token: str) -> dict[str, Any]:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        signing_key = _get_jwks_client(settings.KEYCLOAK_JWKS_URL).get_signing_key_from_jwt(token)
        decode_kwargs: dict[str, Any] = {
            "key": signing_key.key,
            "algorithms": ["RS256"],
            "issuer": settings.KEYCLOAK_ISSUER,
        }
        if settings.KEYCLOAK_AUDIENCE:
            decode_kwargs["audience"] = settings.KEYCLOAK_AUDIENCE
        else:
            decode_kwargs["options"] = {"verify_aud": False}
        return jwt.decode(token, **decode_kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Keycloak token verification failed: %s", exc)
        raise credentials_exception


def claims_has_admin_role(claims: dict[str, Any]) -> bool:
    role_values = []
    realm_access = claims.get("realm_access") or {}
    role_values.extend(str(role).lower() for role in (realm_access.get("roles") or []))
    resource_access = claims.get("resource_access") or {}
    for client_access in resource_access.values():
        role_values.extend(str(role).lower() for role in ((client_access or {}).get("roles") or []))
    return "admin" in role_values
