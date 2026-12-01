"""FastAPI dependencies: authentication, role gates and shared singletons.

This is the gateway's enforcement point. Every protected route declares the
minimum role it needs and gets a `CurrentUser` only if the bearer token is
valid, unexpired and belongs to an active account.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..data.db import get_db
from ..data.models import ROLE_ADMIN, ROLE_ORGANIZER, ROLE_STUDENT, User
from ..data.repositories import Repositories
from .security import TokenError, bearer_from_header, verify_token

_ROLE_RANK = {ROLE_STUDENT: 1, ROLE_ORGANIZER: 2, ROLE_ADMIN: 3}

CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated",
    headers={"WWW-Authenticate": "Bearer"},
)


@dataclass
class CurrentUser:
    id: int
    name: str
    email: str
    role: str
    model: User

    def has_role(self, minimum: str) -> bool:
        return _ROLE_RANK.get(self.role, 0) >= _ROLE_RANK.get(minimum, 99)

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    @property
    def is_organizer(self) -> bool:
        return self.role in (ROLE_ORGANIZER, ROLE_ADMIN)


def get_repos(session: Session = Depends(get_db)) -> Repositories:
    return Repositories(session)


def settings_dep() -> Settings:
    return get_settings()


def _extract_token(request: Request, authorization: Optional[str]) -> Optional[str]:
    token = bearer_from_header(authorization)
    if token:
        return token
    # Browser pages authenticate with the same JWT stored in a cookie.
    return request.cookies.get("scee_token")


def current_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    repos: Repositories = Depends(get_repos),
    settings: Settings = Depends(settings_dep),
) -> CurrentUser:
    token = _extract_token(request, authorization)
    if not token:
        raise CREDENTIALS_EXCEPTION
    try:
        claims = verify_token(token, settings.jwt_secret)
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid credentials: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = repos.users.get(claims.sub)
    if user is None or not user.is_active:
        raise CREDENTIALS_EXCEPTION
    return CurrentUser(id=user.id, name=user.name, email=user.email, role=user.role, model=user)


def optional_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    repos: Repositories = Depends(get_repos),
    settings: Settings = Depends(settings_dep),
) -> Optional[CurrentUser]:
    """For endpoints that personalise when signed in but still work anonymously."""
    try:
        return current_user(request, authorization, repos, settings)
    except HTTPException:
        return None


def require_role(minimum: str) -> Callable[[CurrentUser], CurrentUser]:
    def dependency(user: CurrentUser = Depends(current_user)) -> CurrentUser:
        if not user.has_role(minimum):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"This action requires the {minimum} role or higher.",
            )
        return user

    return dependency


require_student = require_role(ROLE_STUDENT)
require_organizer = require_role(ROLE_ORGANIZER)
require_admin = require_role(ROLE_ADMIN)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else ""
