from fastapi import APIRouter

from app.api.routes import items, login, private, users, utils, interactions, endorsements, reputation
from app.core.config import settings

api_router = APIRouter()
api_router.include_router(login.router)
api_router.include_router(users.router)
api_router.include_router(utils.router)
api_router.include_router(items.router)
api_router.include_router(interactions.router)
api_router.include_router(endorsements.router)
api_router.include_router(reputation.router)


if settings.ENVIRONMENT == "local":
    api_router.include_router(private.router)
