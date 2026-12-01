"""Analytics, reports, certificates, notifications and the edge ingest."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status

from ...config import Settings, get_settings
from ...data.repositories import Repositories
from ...data.schemas import (
    DashboardKpis,
    ForecastOut,
    OccupancyIngest,
    OccupancyOut,
    RegistrationOut,
)
from ...gateway.deps import (
    CurrentUser,
    current_user,
    get_repos,
    require_admin,
    require_organizer,
)
from ...gateway.security import constant_time_equals, signature_for_payload
from ...infrastructure.bus import InProcessBus
from ...services.analytics import AnalyticsService
from ...services.attendance import AttendanceError, AttendanceService
from ...services.certificates import CertificateError, CertificateService
from ...services.ml import ModelRegistry
from ...services.reports import ReportService

router = APIRouter(tags=["analytics"])


def _analytics(request: Request, repos: Repositories) -> AnalyticsService:
    registry: ModelRegistry = request.app.state.registry
    return AnalyticsService(repos, registry, cache=request.app.state.cache)


# --------------------------------------------------------------------------- #
# Dashboards
# --------------------------------------------------------------------------- #
@router.get("/analytics/dashboard", response_model=DashboardKpis)
def dashboard(
    request: Request,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> DashboardKpis:
    return _analytics(request, repos).dashboard()


@router.get("/analytics/trend")
def registration_trend(
    request: Request,
    days: int = Query(default=30, ge=1, le=365),
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return _analytics(request, repos).registration_trend(days)


@router.get("/analytics/breakdown")
def breakdown(
    request: Request,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    service = _analytics(request, repos)
    return {
        "by_category": service.category_breakdown(),
        "by_department": service.department_breakdown(),
        "top_events": service.top_events(limit=6),
        "funnel": service.funnel(),
    }


@router.get("/analytics/live")
def live_overview(
    request: Request,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    rows = _analytics(request, repos).live_overview()
    return {"live_events": len(rows), "events": rows}


@router.get("/analytics/campus-feedback")
def campus_feedback(
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    from ...services.feedback import FeedbackService

    return FeedbackService(repos).campus_analysis()


@router.get("/analytics/me")
def my_summary(
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return _analytics(request, repos).student_summary(user.id)


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
@router.get("/analytics/forecast/{event_id}", response_model=ForecastOut)
def forecast(
    event_id: int,
    request: Request,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> ForecastOut:
    try:
        return _analytics(request, repos).forecast(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/analytics/forecast")
def upcoming_forecasts(
    request: Request,
    limit: int = Query(default=10, ge=1, le=50),
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    service = _analytics(request, repos)
    return {
        "forecasts": service.upcoming_forecasts(limit=limit),
        "at_risk": service.at_risk_events(),
    }


@router.get("/analytics/resource-plan/{event_id}")
def resource_plan(
    event_id: int,
    request: Request,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    try:
        return _analytics(request, repos).resource_plan(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# Post-event reports
# --------------------------------------------------------------------------- #
@router.get("/reports/{event_id}")
def get_report(
    event_id: int,
    request: Request,
    regenerate: bool = Query(default=False),
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    service = ReportService(repos, request.app.state.registry)
    if not regenerate:
        existing = service.latest(event_id)
        if existing is not None:
            return existing
    try:
        return service.build(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# Certificates
# --------------------------------------------------------------------------- #
@router.get("/certificates")
def my_certificates(
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return {"certificates": CertificateService(repos).for_user(user.id)}


@router.post("/certificates/{event_id}")
def claim_certificate(
    event_id: int,
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    bus: InProcessBus = request.app.state.bus
    try:
        certificate = CertificateService(repos, bus).issue(event_id, user.id)
    except CertificateError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"serial": certificate.serial, "issued_at": certificate.issued_at.isoformat()}


@router.get("/certificates/verify/{serial}")
def verify_certificate(serial: str, repos: Repositories = Depends(get_repos)) -> dict:
    """Public endpoint - anyone holding a serial can confirm authenticity."""
    return CertificateService(repos).verify(serial)


@router.get("/certificates/{serial}/text")
def certificate_text(
    serial: str,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    service = CertificateService(repos)
    record = repos.certificates.by_serial(serial)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown serial")
    if record.user_id != user.id and not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="This certificate is not yours"
        )
    return {"serial": serial, "body": service.render_text(serial)}


# --------------------------------------------------------------------------- #
# Student self-service
# --------------------------------------------------------------------------- #
@router.get("/me/registrations", response_model=list[RegistrationOut])
def my_registrations(
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> list[RegistrationOut]:
    return [
        RegistrationOut.model_validate(r) for r in repos.registrations.for_user(user.id)
    ]


@router.get("/me/notifications")
def my_notifications(
    limit: int = Query(default=30, ge=1, le=100),
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    rows = repos.notifications.for_user(user.id, limit=limit)
    return {
        "unread": repos.notifications.unread_count(user.id),
        "notifications": [
            {
                "id": n.id, "title": n.title, "body": n.body, "event_id": n.event_id,
                "channel": n.channel, "read": n.read_at is not None,
                "created_at": n.created_at.isoformat(),
            }
            for n in rows
        ],
    }


@router.post("/me/notifications/read")
def mark_notifications_read(
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    marked = repos.notifications.mark_read(user.id)
    repos.commit()
    return {"marked_read": marked}


# --------------------------------------------------------------------------- #
# Edge device ingest (computer vision)
# --------------------------------------------------------------------------- #
@router.post("/edge/occupancy", response_model=OccupancyOut,
             status_code=status.HTTP_201_CREATED)
def ingest_occupancy(
    payload: OccupancyIngest,
    request: Request,
    x_edge_signature: Optional[str] = Header(default=None),
    repos: Repositories = Depends(get_repos),
    settings: Settings = Depends(get_settings),
) -> OccupancyOut:
    """Accept anonymised counts from a venue edge device.

    Devices authenticate with an HMAC over the payload rather than a user
    token, because they act on behalf of a venue, not a person. No imagery is
    accepted by this endpoint - only aggregate counts.
    """
    expected = signature_for_payload(
        payload.model_dump(exclude={"recorded_at"}), settings.edge_shared_secret
    )
    if not x_edge_signature or not constant_time_equals(expected, x_edge_signature):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Edge-Signature",
        )

    bus: InProcessBus = request.app.state.bus
    try:
        reading = AttendanceService(repos, bus).ingest_occupancy(payload)
    except AttendanceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return OccupancyOut.model_validate(reading)


# --------------------------------------------------------------------------- #
# Administration
# --------------------------------------------------------------------------- #
@router.get("/admin/overview")
def admin_overview(
    request: Request,
    _user: CurrentUser = Depends(require_admin),
    repos: Repositories = Depends(get_repos),
) -> dict:
    service = _analytics(request, repos)
    bus: InProcessBus = request.app.state.bus
    cache = request.app.state.cache
    return {
        "kpis": service.dashboard().model_dump(),
        "ml": service.ml_health(),
        "users": {
            "total": repos.users.count(),
            "students": repos.users.count(role="student"),
            "organizers": repos.users.count(role="organizer"),
            "admins": repos.users.count(role="admin"),
        },
        "infrastructure": {
            "bus_processed": bus.processed,
            "bus_recent": bus.recent(limit=10),
            "cache": cache.stats() if hasattr(cache, "stats") else {},
        },
        "escalations": [
            {
                "question": t.question, "confidence": t.confidence,
                "created_at": t.created_at.isoformat(),
            }
            for t in repos.chat.escalations(limit=10)
        ],
    }


@router.get("/admin/audit")
def audit_log(
    limit: int = Query(default=50, ge=1, le=500),
    _user: CurrentUser = Depends(require_admin),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return {
        "entries": [
            {
                "action": e.action, "actor_id": e.actor_id, "entity": e.entity,
                "entity_id": e.entity_id, "meta": e.meta,
                "created_at": e.created_at.isoformat(),
            }
            for e in repos.audit.recent(limit=limit)
        ]
    }


@router.get("/admin/users")
def list_users(
    role: Optional[str] = None,
    _user: CurrentUser = Depends(require_admin),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return {
        "users": [
            {
                "id": u.id, "name": u.name, "email": u.email, "role": u.role,
                "department": u.department, "year": u.year, "is_active": u.is_active,
            }
            for u in repos.users.list(role=role)
        ]
    }


@router.post("/admin/users/{user_id}/role")
def set_user_role(
    user_id: int,
    role: str = Query(...),
    user: CurrentUser = Depends(require_admin),
    repos: Repositories = Depends(get_repos),
) -> dict:
    from ...services.auth import AuthError, AuthService

    try:
        target = AuthService(repos).set_role(user.model, user_id, role)
    except AuthError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"user_id": target.id, "role": target.role}
