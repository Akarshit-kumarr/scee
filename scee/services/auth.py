"""User and authentication service."""

from __future__ import annotations

from typing import Optional

from ..config import Settings, get_settings
from ..data.models import ROLE_STUDENT, User
from ..data.repositories import Repositories
from ..data.schemas import LoginRequest, RegisterRequest, TokenResponse, UserOut, UserUpdate
from ..gateway.security import (
    create_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.auth")


class AuthError(Exception):
    pass


class AuthService:
    def __init__(self, repos: Repositories, settings: Optional[Settings] = None) -> None:
        self.repos = repos
        self.settings = settings or get_settings()

    def register(self, payload: RegisterRequest, ip: str = "") -> TokenResponse:
        if self.repos.users.by_email(payload.email) is not None:
            raise AuthError("An account with this email already exists")

        user = self.repos.users.create(
            name=payload.name.strip(),
            email=payload.email,
            password_hash=hash_password(payload.password),
            role=ROLE_STUDENT,
            department=payload.department,
            year=payload.year,
            registration_no=payload.registration_no,
            interests=[i.strip().lower() for i in payload.interests if i.strip()][:12],
            language=payload.language if payload.language else "en",
        )
        self.repos.audit.log(
            "user.registered", actor_id=user.id, entity="user", entity_id=user.id,
            meta={"email": user.email}, ip=ip,
        )
        self.repos.commit()
        log.info("registered user %s", user.email)
        return self._token_for(user)

    def login(self, payload: LoginRequest, ip: str = "") -> TokenResponse:
        user = self.repos.users.by_email(payload.email)
        # Verify against a dummy hash when the account is missing so that a
        # wrong email and a wrong password take the same amount of time.
        stored = user.password_hash if user else hash_password("not-a-real-password")

        if not verify_password(payload.password, stored) or user is None:
            self.repos.audit.log(
                "auth.failed", entity="user", meta={"email": payload.email}, ip=ip
            )
            self.repos.commit()
            raise AuthError("Incorrect email or password")

        if not user.is_active:
            raise AuthError("This account has been deactivated")

        if needs_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)

        self.repos.audit.log(
            "auth.login", actor_id=user.id, entity="user", entity_id=user.id, ip=ip
        )
        self.repos.commit()
        return self._token_for(user)

    def _token_for(self, user: User) -> TokenResponse:
        token, expires_in = create_access_token(
            user_id=user.id, role=user.role, email=user.email, name=user.name,
            secret=self.settings.jwt_secret, ttl_minutes=self.settings.jwt_ttl_minutes,
        )
        return TokenResponse(
            access_token=token, expires_in=expires_in, user=UserOut.model_validate(user)
        )

    def update_profile(self, user: User, payload: UserUpdate) -> User:
        changes = payload.model_dump(exclude_unset=True, exclude_none=True)
        if "interests" in changes:
            changes["interests"] = [
                i.strip().lower() for i in changes["interests"] if i.strip()
            ][:12]
        for field, value in changes.items():
            setattr(user, field, value)
        self.repos.audit.log(
            "user.updated", actor_id=user.id, entity="user", entity_id=user.id,
            meta={"fields": sorted(changes)},
        )
        self.repos.commit()
        return user

    def change_password(self, user: User, current: str, new: str) -> None:
        if not verify_password(current, user.password_hash):
            raise AuthError("Current password is incorrect")
        if len(new) < 8:
            raise AuthError("New password must be at least 8 characters")
        user.password_hash = hash_password(new)
        self.repos.audit.log(
            "user.password_changed", actor_id=user.id, entity="user", entity_id=user.id
        )
        self.repos.commit()

    def set_role(self, actor: User, target_user_id: int, role: str) -> User:
        """Admin-only role assignment."""
        from ..data.models import ALL_ROLES

        if actor.role != "admin":
            raise AuthError("Only an administrator can change roles")
        if role not in ALL_ROLES:
            raise AuthError(f"Unknown role {role!r}")
        target = self.repos.users.get(target_user_id)
        if target is None:
            raise AuthError("User not found")
        if target.id == actor.id and role != "admin":
            raise AuthError("You cannot remove your own administrator role")

        target.role = role
        self.repos.audit.log(
            "user.role_changed", actor_id=actor.id, entity="user", entity_id=target.id,
            meta={"role": role},
        )
        self.repos.commit()
        return target

    def export_my_data(self, user: User) -> dict:
        """DPDPA data-portability: everything held about this user."""
        return {
            "profile": UserOut.model_validate(user).model_dump(),
            "registrations": [
                {
                    "event_id": r.event_id,
                    "event_title": r.event.title if r.event else None,
                    "status": r.status,
                    "registered_at": r.created_at.isoformat(),
                }
                for r in self.repos.registrations.for_user(user.id, active_only=False)
            ],
            "attendance": sorted(self.repos.attendance.user_event_ids(user.id)),
            "certificates": [
                {"serial": c.serial, "event_id": c.event_id,
                 "issued_at": c.issued_at.isoformat()}
                for c in self.repos.certificates.for_user(user.id)
            ],
            "notifications": [
                {"title": n.title, "created_at": n.created_at.isoformat()}
                for n in self.repos.notifications.for_user(user.id, limit=200)
            ],
            "note": "Venue occupancy data is aggregate-only and holds no identifier "
                    "linking it to you.",
        }

    def delete_my_account(self, user: User) -> dict:
        """DPDPA erasure: anonymise rather than orphan historical analytics.

        Attendance and occupancy aggregates stay (they carry no identity after
        this), while the profile, email and interests are cleared.
        """
        from ..gateway.security import anonymise

        pseudonym = anonymise(user.email, self.settings.jwt_secret)
        user.name = f"Deleted user {pseudonym[:8]}"
        user.email = f"deleted-{pseudonym}@invalid.local"
        user.password_hash = hash_password(f"disabled-{pseudonym}")
        user.interests = []
        user.department = None
        user.year = None
        user.registration_no = None
        user.consent_analytics = False
        user.is_active = False

        self.repos.audit.log(
            "user.deleted", actor_id=None, entity="user", entity_id=user.id,
            meta={"pseudonym": pseudonym},
        )
        self.repos.commit()
        return {"deleted": True, "pseudonym": pseudonym}
