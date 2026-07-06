import re
import secrets
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import col, delete, func, select

from app import crud
from app.api.deps import (
    CurrentUser,
    SessionDep,
    TokenDep,
    get_current_active_superuser,
)
from app.core import user_management_client
from app.models import (
    Item,
    Message,
    ProfileDetailsPublic,
    ProfileDetailsUpdate,
    UpdatePassword,
    User,
    UserCreate,
    UserPublic,
    UserRegister,
    UsersPublic,
    UserUpdate,
    UserUpdateMe,
)

router = APIRouter(prefix="/users", tags=["users"])


def _split_full_name(full_name: str | None) -> tuple[str, str]:
    parts = (full_name or "").strip().split(None, 1)
    first_name = parts[0] if parts else "User"
    last_name = parts[1] if len(parts) > 1 else first_name
    return first_name, last_name


def _username_from_email(email: str) -> str:
    local_part = email.split("@", 1)[0]
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", local_part) or "user"


def _register_remote_user(
    *,
    email: str,
    password: str,
    full_name: str | None,
    organization: str,
    incorporation: str,
    address: str,
    vat_no: str,
    position_title: str,
    phone: str,
) -> dict[str, Any]:
    first_name, last_name = _split_full_name(full_name)
    username = _username_from_email(email)
    payload = {
        "first_name": first_name,
        "last_name": last_name,
        "username": username,
        "type": "consumer",
        "username_email": email,
        "password": password,
        "organization": organization,
        "incorporation": incorporation,
        "address": address,
        "vat_no": vat_no,
        "position_title": position_title,
        "phone": phone,
    }
    try:
        return user_management_client.register(payload)
    except HTTPException as exc:
        if exc.status_code == 400 and "username" in str(exc.detail).lower():
            payload["username"] = f"{username}_{secrets.token_hex(3)}"
            return user_management_client.register(payload)
        raise


def _create_shadow_user(session: SessionDep, remote_user: dict[str, Any], full_name: str | None) -> User:
    user = User(
        id=uuid.uuid4(),
        email=remote_user["username_email"],
        full_name=full_name,
        keycloak_sub=remote_user.get("keycloak_sub"),
        hashed_password=None,
        is_active=True,
        is_superuser=False,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.get(
    "/",
    dependencies=[Depends(get_current_active_superuser)],
    response_model=UsersPublic,
)
def read_users(session: SessionDep, skip: int = 0, limit: int = 100) -> Any:
    """
    Retrieve users.
    """

    count_statement = select(func.count()).select_from(User)
    count = session.exec(count_statement).one()

    statement = select(User).offset(skip).limit(limit)
    users = session.exec(statement).all()

    return UsersPublic(data=users, count=count)



_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@router.get("/search", response_model=UsersPublic)
def search_users_endpoint(
    session: SessionDep,
    current_user: CurrentUser,
    token: TokenDep,
    query: str = Query(..., description="Search query: name/email substring, exact user id, or exact email"),
    limit: int = Query(20, description="Maximum results to return"),
) -> Any:
    """Search users by email or full name (fuzzy). Also resolves an exact RepuLink
    user id, or an exact email via the remote Keycloak-backed User Management
    Service if no local match exists yet -- so users who have a DIPS/Keycloak
    account but have never logged into RepuLink can still be found and
    interacted with or endorsed (a local shadow row is created for them)."""
    query = query.strip()
    if not query:
        return UsersPublic(data=[], count=0)

    seen_ids: set[uuid.UUID] = set()
    results: list[User] = []

    def add(user: User | None) -> None:
        if user and user.id != current_user.id and user.id not in seen_ids:
            seen_ids.add(user.id)
            results.append(user)

    try:
        exact_id = uuid.UUID(query)
    except ValueError:
        exact_id = None

    if exact_id is not None:
        add(session.get(User, exact_id))
    else:
        for user in crud.search_users(session=session, query=query, limit=limit):
            add(user)

        if _EMAIL_RE.match(query) and not any(u.email == query for u in results):
            remote_user = user_management_client.get_user_details(
                user_email=query, bearer_token=token
            )
            if remote_user:
                add(
                    crud.get_or_create_shadow_user(
                        session=session,
                        email=remote_user.get("username_email", query),
                        full_name=remote_user.get("name"),
                        keycloak_sub=remote_user.get("keycloak_sub"),
                    )
                )

    results = results[:limit]
    return UsersPublic(data=results, count=len(results))


@router.post(
    "/", dependencies=[Depends(get_current_active_superuser)], response_model=UserPublic
)
def create_user(*, session: SessionDep, user_in: UserCreate) -> Any:
    """
    Create new user (registers with Keycloak via the remote User Management Service).
    """
    user = crud.get_user_by_email(session=session, email=user_in.email)
    if user:
        raise HTTPException(
            status_code=400,
            detail="The user with this email already exists in the system.",
        )

    remote_user = _register_remote_user(
        email=user_in.email,
        password=user_in.password,
        full_name=user_in.full_name,
        organization=user_in.organization,
        incorporation=user_in.incorporation,
        address=user_in.address,
        vat_no=user_in.vat_no,
        position_title=user_in.position_title,
        phone=user_in.phone,
    )
    user = _create_shadow_user(session, remote_user, user_in.full_name)
    user.is_superuser = user_in.is_superuser
    user.is_active = user_in.is_active
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.patch("/me", response_model=UserPublic)
def update_user_me(
    *, session: SessionDep, user_in: UserUpdateMe, current_user: CurrentUser
) -> Any:
    """
    Update own user.
    """

    if user_in.email:
        existing_user = crud.get_user_by_email(session=session, email=user_in.email)
        if existing_user and existing_user.id != current_user.id:
            raise HTTPException(
                status_code=409, detail="User with this email already exists"
            )
    user_data = user_in.model_dump(exclude_unset=True)
    current_user.sqlmodel_update(user_data)
    session.add(current_user)
    session.commit()
    session.refresh(current_user)
    return current_user


@router.patch("/me/password", response_model=Message)
def update_password_me(
    *, body: UpdatePassword, current_user: CurrentUser, token: TokenDep
) -> Any:
    """
    Update own password (proxied to Keycloak via the remote User Management Service).
    """
    if body.current_password == body.new_password:
        raise HTTPException(
            status_code=400, detail="New password cannot be the same as the current one"
        )
    user_management_client.update_password(
        bearer_token=token, username_email=current_user.email, new_password=body.new_password
    )
    return Message(message="Password updated successfully")


@router.get("/me", response_model=UserPublic)
def read_user_me(current_user: CurrentUser) -> Any:
    """
    Get current user.
    """
    return current_user


def _fetch_profile_details(email: str, token: str) -> ProfileDetailsPublic:
    remote_user = user_management_client.get_user_details(user_email=email, bearer_token=token)
    if remote_user is None:
        raise HTTPException(status_code=404, detail="Profile details not found")
    return ProfileDetailsPublic(
        organization=remote_user.get("organization") or "",
        incorporation=remote_user.get("incorporation") or "",
        address=remote_user.get("address") or "",
        vat_no=remote_user.get("vat_no") or "",
        position_title=remote_user.get("position_title") or "",
        phone=remote_user.get("phone") or "",
    )


@router.get("/me/profile", response_model=ProfileDetailsPublic)
def read_profile_details_me(current_user: CurrentUser, token: TokenDep) -> Any:
    """Read the profile details (organization, address, etc.) collected at signup
    and stored in the remote User Management Service."""
    return _fetch_profile_details(current_user.email, token)


@router.patch("/me/profile", response_model=ProfileDetailsPublic)
def update_profile_details_me(
    *, body: ProfileDetailsUpdate, current_user: CurrentUser, token: TokenDep
) -> Any:
    """Update profile details, proxied to the remote User Management Service."""
    fields = body.model_dump(exclude_unset=True, exclude_none=True)
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")
    user_management_client.update_user_details(
        bearer_token=token, username_email=current_user.email, fields=fields
    )
    return _fetch_profile_details(current_user.email, token)


@router.delete("/me", response_model=Message)
def delete_user_me(session: SessionDep, current_user: CurrentUser) -> Any:
    """
    Delete own user.
    """
    if current_user.is_superuser:
        raise HTTPException(
            status_code=403, detail="Super users are not allowed to delete themselves"
        )
    session.delete(current_user)
    session.commit()
    return Message(message="User deleted successfully")


@router.post("/signup", response_model=UserPublic)
def register_user(session: SessionDep, user_in: UserRegister) -> Any:
    """
    Create new user without the need to be logged in (registers with Keycloak via the
    remote User Management Service).
    """
    user = crud.get_user_by_email(session=session, email=user_in.email)
    if user:
        raise HTTPException(
            status_code=400,
            detail="The user with this email already exists in the system",
        )
    remote_user = _register_remote_user(
        email=user_in.email,
        password=user_in.password,
        full_name=user_in.full_name,
        organization=user_in.organization,
        incorporation=user_in.incorporation,
        address=user_in.address,
        vat_no=user_in.vat_no,
        position_title=user_in.position_title,
        phone=user_in.phone,
    )
    user = _create_shadow_user(session, remote_user, user_in.full_name)
    return user


@router.get("/{user_id}", response_model=UserPublic)
def read_user_by_id(
    user_id: uuid.UUID, session: SessionDep, current_user: CurrentUser
) -> Any:
    """
    Get a specific user by id.
    """
    user = session.get(User, user_id)
    if user == current_user:
        return user
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=403,
            detail="The user doesn't have enough privileges",
        )
    return user


@router.patch(
    "/{user_id}",
    dependencies=[Depends(get_current_active_superuser)],
    response_model=UserPublic,
)
def update_user(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    user_in: UserUpdate,
) -> Any:
    """
    Update a user.
    """

    db_user = session.get(User, user_id)
    if not db_user:
        raise HTTPException(
            status_code=404,
            detail="The user with this id does not exist in the system",
        )
    if user_in.email:
        existing_user = crud.get_user_by_email(session=session, email=user_in.email)
        if existing_user and existing_user.id != user_id:
            raise HTTPException(
                status_code=409, detail="User with this email already exists"
            )

    db_user = crud.update_user(session=session, db_user=db_user, user_in=user_in)
    return db_user


@router.delete("/{user_id}", dependencies=[Depends(get_current_active_superuser)])
def delete_user(
    session: SessionDep, current_user: CurrentUser, user_id: uuid.UUID
) -> Message:
    """
    Delete a user.
    """
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user == current_user:
        raise HTTPException(
            status_code=403, detail="Super users are not allowed to delete themselves"
        )
    statement = delete(Item).where(col(Item.owner_id) == user_id)
    session.exec(statement)  # type: ignore
    session.delete(user)
    session.commit()
    return Message(message="User deleted successfully")
