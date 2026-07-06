import uuid
from datetime import datetime
from typing import Any

from sqlmodel import Session, select
from sqlalchemy import or_

from app.core.security import get_password_hash, verify_password
from app.models import Item, ItemCreate, User, UserCreate, UserUpdate


def create_user(*, session: Session, user_create: UserCreate) -> User:
    db_obj = User.model_validate(
        user_create, update={"hashed_password": get_password_hash(user_create.password)}
    )
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    return db_obj


def update_user(*, session: Session, db_user: User, user_in: UserUpdate) -> Any:
    user_data = user_in.model_dump(exclude_unset=True)
    extra_data = {}
    if "password" in user_data:
        password = user_data["password"]
        hashed_password = get_password_hash(password)
        extra_data["hashed_password"] = hashed_password
    db_user.sqlmodel_update(user_data, update=extra_data)
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return db_user


def get_user_by_email(*, session: Session, email: str) -> User | None:
    statement = select(User).where(User.email == email)
    session_user = session.exec(statement).first()
    return session_user


def search_users(*, session: Session, query: str, limit: int = 10) -> list[User]:
    """Search users by email or full_name (case-insensitive)."""
    statement = select(User).where(
        or_(User.email.ilike(f"%{query}%"), User.full_name.ilike(f"%{query}%"))
    ).limit(limit)
    results = session.exec(statement).all()
    return results


def get_or_create_shadow_user(
    *, session: Session, email: str, full_name: str | None, keycloak_sub: str | None
) -> User:
    """Get or create a local shadow User row for an identity that already exists in
    Keycloak/the remote User Management Service but has never logged into RepuLink
    directly (e.g. found via an exact email lookup during user search)."""
    user = None
    if keycloak_sub:
        user = session.exec(select(User).where(User.keycloak_sub == keycloak_sub)).first()
    if user is None:
        user = session.exec(select(User).where(User.email == email)).first()

    if user is None:
        user = User(
            id=uuid.uuid4(),
            email=email,
            full_name=full_name,
            keycloak_sub=keycloak_sub,
            hashed_password=None,
            is_active=True,
            is_superuser=False,
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user

    changed = False
    if keycloak_sub and user.keycloak_sub != keycloak_sub:
        user.keycloak_sub = keycloak_sub
        changed = True
    if full_name and not user.full_name:
        user.full_name = full_name
        changed = True
    if changed:
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


def authenticate(*, session: Session, email: str, password: str) -> User | None:
    db_user = get_user_by_email(session=session, email=email)
    if not db_user:
        return None
    if not verify_password(password, db_user.hashed_password):
        return None
    return db_user


def create_item(*, session: Session, item_in: ItemCreate, owner_id: uuid.UUID) -> Item:
    db_item = Item.model_validate(item_in, update={"owner_id": owner_id})
    session.add(db_item)
    session.commit()
    session.refresh(db_item)
    return db_item


def create_interaction(
    *, session: Session, initiator_id: uuid.UUID, target_id: uuid.UUID, message: str | None = None
) -> "Interaction":
    from app.models import Interaction, InteractionCreate
    from sqlmodel import select

    if initiator_id == target_id:
        raise ValueError("Cannot create an interaction with yourself")

    # prevent duplicate pending interactions from same initiator to same target
    statement = select(Interaction).where(
        (Interaction.initiator_id == initiator_id)
        & (Interaction.target_id == target_id)
        & (Interaction.status == "pending")
    )
    existing = session.exec(statement).first()
    if existing:
        raise ValueError("A pending interaction already exists")

    interaction_in = InteractionCreate.model_validate({"target_id": target_id, "message": message})
    db_obj = Interaction.model_validate(interaction_in, update={"initiator_id": initiator_id})
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    return db_obj


def respond_interaction(
    *, session: Session, interaction_id: uuid.UUID, responder_id: uuid.UUID, accept: bool
) -> "Interaction":
    from app.models import Interaction

    db_obj = session.get(Interaction, interaction_id)
    if not db_obj:
        raise ValueError("Interaction not found")
    # only target can respond
    if db_obj.target_id != responder_id:
        raise ValueError("Not authorized to respond to this interaction")
    db_obj.status = "accepted" if accept else "denied"
    db_obj.updated_at = __import__("datetime").datetime.utcnow()
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    return db_obj


def get_user_interactions(
    *, session: Session, user_id: uuid.UUID, role: str | None = None, skip: int = 0, limit: int = 100
) -> list["Interaction"]:
    from app.models import Interaction
    from sqlmodel import select

    statement = select(Interaction)
    if role == "initiator":
        statement = statement.where(Interaction.initiator_id == user_id)
    elif role == "target":
        statement = statement.where(Interaction.target_id == user_id)
    else:
        statement = statement.where((Interaction.initiator_id == user_id) | (Interaction.target_id == user_id))
    statement = statement.offset(skip).limit(limit)
    results = session.exec(statement).all()
    return results


def get_interactions_between_users(
    *, session: Session, user_a: uuid.UUID, user_b: uuid.UUID
) -> list["Interaction"]:
    from app.models import Interaction
    from sqlmodel import select

    statement = (
        select(Interaction)
        .where(
            ((Interaction.initiator_id == user_a) & (Interaction.target_id == user_b))
            | ((Interaction.initiator_id == user_b) & (Interaction.target_id == user_a))
        )
        .order_by(Interaction.created_at.desc())
    )
    return session.exec(statement).all()


def add_rating(*, session: Session, interaction_id: uuid.UUID, rater_id: uuid.UUID, rating: int, comment: str | None = None) -> "Rating":
    from app.models import Interaction, Rating, RatingCreate
    from sqlmodel import select

    interaction = session.get(Interaction, interaction_id)
    if not interaction:
        raise ValueError("Interaction not found")
    if interaction.status != "accepted":
        raise ValueError("Can only rate an accepted interaction")
    # Only initiator or target may rate
    if rater_id not in (interaction.initiator_id, interaction.target_id):
        raise ValueError("Not authorized to rate this interaction")

    # Prevent duplicate rating by same rater for same interaction
    statement = select(Rating).where(
        (Rating.interaction_id == interaction_id) & (Rating.rater_id == rater_id)
    )
    existing = session.exec(statement).first()
    if existing:
        raise ValueError("User has already rated this interaction")

    rating_in = RatingCreate.model_validate({"rating": rating, "comment": comment})
    db_obj = Rating.model_validate(rating_in, update={"interaction_id": interaction_id, "rater_id": rater_id})
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    recompute_and_persist_reputation(session=session)
    return db_obj


def get_ratings_for_interaction(*, session: Session, interaction_id: uuid.UUID) -> list["Rating"]:
    from app.models import Rating
    from sqlmodel import select

    statement = select(Rating).where(Rating.interaction_id == interaction_id)
    return session.exec(statement).all()


def recompute_and_persist_reputation(*, session: Session) -> dict[uuid.UUID, float]:
    """Run one step of the RepuLink global reputation engine and persist the
    result: updates User.reputation_score and appends a ReputationHistory row
    per user. Triggered after every rating or endorsement event."""
    from app.core.reputation import recompute_all_reputations
    from app.models import ReputationHistory

    scores = recompute_all_reputations(session)
    now = datetime.utcnow()
    for user_id, score in scores.items():
        user = session.get(User, user_id)
        if user:
            user.reputation_score = score
            session.add(user)
        session.add(ReputationHistory(user_id=user_id, score=score, created_at=now))
    session.commit()
    return scores


# Numerical stabilizer c in RepuLink's T_ij = (p_ij - n_ij) / (p_ij + n_ij + c), Eq. 2
TRUST_SCORE_C = 0.0001


def get_trust_scores_for_user(*, session: Session, user_id: uuid.UUID) -> list[dict[str, Any]]:
    """Pairwise local trust (RepuLink paper Eq. 2) of each user rated by user_id, built solely
    from user_id's own ratings of that counterpart."""
    from app.models import Rating, Interaction, User

    statement = (
        select(Rating, Interaction)
        .join(Interaction, Rating.interaction_id == Interaction.id)
        .where(Rating.rater_id == user_id)
    )
    rows = session.exec(statement).all()

    aggregates: dict[uuid.UUID, dict[str, float]] = {}
    for rating, interaction in rows:
        ratee_id = (
            interaction.target_id
            if interaction.initiator_id == user_id
            else interaction.initiator_id
        )
        agg = aggregates.setdefault(ratee_id, {"positive": 0.0, "negative": 0.0, "count": 0})
        if rating.rating > 0:
            agg["positive"] += rating.rating
        elif rating.rating < 0:
            agg["negative"] += abs(rating.rating)
        agg["count"] += 1

    results = []
    for ratee_id, agg in aggregates.items():
        ratee = session.get(User, ratee_id)
        if not ratee:
            continue
        p, n = agg["positive"], agg["negative"]
        trust_score = (p - n) / (p + n + TRUST_SCORE_C)
        results.append(
            {
                "user_id": ratee_id,
                "user_email": ratee.email,
                "user_full_name": ratee.full_name,
                "positive_score": p,
                "negative_score": n,
                "trust_score": trust_score,
                "rating_count": int(agg["count"]),
            }
        )

    results.sort(key=lambda r: r["trust_score"], reverse=True)
    return results


def create_or_update_endorsement(
    *, session: Session, endorser_id: uuid.UUID, endorsed_id: uuid.UUID, confidence: float
) -> "Endorsement":
    from app.models import Endorsement, EndorsementCreate

    if endorser_id == endorsed_id:
        raise ValueError("Cannot endorse yourself")

    statement = select(Endorsement).where(
        (Endorsement.endorser_id == endorser_id)
        & (Endorsement.endorsed_id == endorsed_id)
    )
    existing = session.exec(statement).first()

    if existing:
        existing.confidence = confidence
        existing.updated_at = datetime.utcnow()
        session.add(existing)
        session.commit()
        session.refresh(existing)
        recompute_and_persist_reputation(session=session)
        return existing
    else:
        endorsement_in = EndorsementCreate(endorsed_id=endorsed_id, confidence=confidence)
        db_obj = Endorsement.model_validate(endorsement_in, update={"endorser_id": endorser_id})
        session.add(db_obj)
        session.commit()
        session.refresh(db_obj)
        recompute_and_persist_reputation(session=session)
        return db_obj


def get_endorsements_by_user(*, session: Session, endorser_id: uuid.UUID) -> list["Endorsement"]:
    from app.models import Endorsement

    statement = select(Endorsement).where(Endorsement.endorser_id == endorser_id)
    return session.exec(statement).all()


def get_endorsers_for_user(*, session: Session, endorsed_id: uuid.UUID) -> list["Endorsement"]:
    from app.models import Endorsement

    statement = select(Endorsement).where(Endorsement.endorsed_id == endorsed_id)
    return session.exec(statement).all()


def get_endorsements_with_user_info(
    *, session: Session, endorser_id: uuid.UUID
) -> list[dict[str, Any]]:
    """Get all endorsements by a user with endorsed user info"""
    from app.models import Endorsement, User

    statement = (
        select(Endorsement, User.email, User.full_name)
        .join(User, Endorsement.endorsed_id == User.id)
        .where(Endorsement.endorser_id == endorser_id)
    )
    results = session.exec(statement).all()
    return [
        {
            "id": e.id,
            "endorser_id": e.endorser_id,
            "endorsed_id": e.endorsed_id,
            "confidence": e.confidence,
            "created_at": e.created_at,
            "updated_at": e.updated_at,
            "user_email": email,
            "user_full_name": full_name,
        }
        for e, email, full_name in results
    ]


def get_endorsers_with_user_info(
    *, session: Session, endorsed_id: uuid.UUID
) -> list[dict[str, Any]]:
    """Get all endorsers of a user with endorser user info"""
    from app.models import Endorsement, User

    statement = (
        select(Endorsement, User.email, User.full_name)
        .join(User, Endorsement.endorser_id == User.id)
        .where(Endorsement.endorsed_id == endorsed_id)
    )
    results = session.exec(statement).all()
    return [
        {
            "id": e.id,
            "endorser_id": e.endorser_id,
            "endorsed_id": e.endorsed_id,
            "confidence": e.confidence,
            "created_at": e.created_at,
            "updated_at": e.updated_at,
            "user_email": email,
            "user_full_name": full_name,
        }
        for e, email, full_name in results
    ]

