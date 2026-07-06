from typing import Any

from fastapi import APIRouter
from sqlmodel import select

from app.api.deps import CurrentUser, SessionDep
from app.models import ReputationHistory, ReputationHistoryPublic, User

router = APIRouter(prefix="/reputation", tags=["reputation"])


@router.get("/me/history", response_model=ReputationHistoryPublic)
def get_my_reputation_history(session: SessionDep, current_user: CurrentUser) -> Any:
    """RepuLink global reputation (R_j) history for the current user, plus
    their current rank among all users by reputation_score."""
    history = session.exec(
        select(ReputationHistory)
        .where(ReputationHistory.user_id == current_user.id)
        .order_by(ReputationHistory.created_at)
    ).all()

    all_scores = session.exec(select(User.reputation_score)).all()
    total_users = len(all_scores)
    rank = sum(1 for score in all_scores if score > current_user.reputation_score) + 1

    return {
        "history": [{"score": h.score, "created_at": h.created_at} for h in history],
        "current_score": current_user.reputation_score,
        "rank": rank,
        "total_users": total_users,
    }
