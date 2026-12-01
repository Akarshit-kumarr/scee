"""Event catalogue, registration, check-in and feedback endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status

from ...data.repositories import Repositories
from ...data.schemas import (
    AttendanceOut,
    CheckInRequest,
    EventCreate,
    EventDetail,
    EventOut,
    EventUpdate,
    FeedbackCreate,
    FeedbackOut,
    RegistrationOut,
    VenueOut,
)
from ...gateway.deps import (
    CurrentUser,
    current_user,
    get_repos,
    optional_user,
    require_organizer,
)
from ...infrastructure.bus import InProcessBus
from ...services.attendance import AttendanceError, AttendanceService
from ...services.events import EventService, EventServiceError
from ...services.feedback import FeedbackError, FeedbackService
from ...services.registrations import RegistrationError, RegistrationService

router = APIRouter(tags=["events"])


def get_bus(request: Request) -> InProcessBus:
    return request.app.state.bus


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #
@router.get("/venues", response_model=list[VenueOut])
def list_venues(repos: Repositories = Depends(get_repos)) -> list[VenueOut]:
    return [VenueOut.model_validate(v) for v in repos.venues.list()]


@router.get("/events", response_model=list[EventOut])
def list_events(
    q: Optional[str] = Query(default=None, description="Free-text search"),
    category: Optional[str] = None,
    department: Optional[str] = None,
    upcoming_only: bool = True,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repos: Repositories = Depends(get_repos),
) -> list[EventOut]:
    events = EventService(repos).search(
        query=q, category=category, department=department,
        upcoming_only=upcoming_only, limit=limit, offset=offset,
    )
    return [EventOut.model_validate(e) for e in events]


@router.get("/events/live", response_model=list[EventOut])
def live_events(repos: Repositories = Depends(get_repos)) -> list[EventOut]:
    return [EventOut.model_validate(e) for e in repos.events.live()]


@router.get("/events/{event_id}", response_model=EventDetail)
def event_detail(
    event_id: int,
    viewer: Optional[CurrentUser] = Depends(optional_user),
    repos: Repositories = Depends(get_repos),
) -> EventDetail:
    try:
        return EventService(repos).detail(
            event_id, viewer.model if viewer else None
        )
    except EventServiceError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/events", response_model=EventOut, status_code=status.HTTP_201_CREATED)
def create_event(
    payload: EventCreate,
    request: Request,
    user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> EventOut:
    try:
        event = EventService(repos, get_bus(request)).create(payload, user.model)
    except EventServiceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return EventOut.model_validate(event)


@router.patch("/events/{event_id}", response_model=EventOut)
def update_event(
    event_id: int,
    payload: EventUpdate,
    request: Request,
    user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> EventOut:
    try:
        event = EventService(repos, get_bus(request)).update(event_id, payload, user.model)
    except EventServiceError as exc:
        code = (status.HTTP_404_NOT_FOUND if "not found" in str(exc)
                else status.HTTP_403_FORBIDDEN if "only manage" in str(exc)
                else status.HTTP_400_BAD_REQUEST)
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return EventOut.model_validate(event)


@router.post("/events/{event_id}/cancel", response_model=EventOut)
def cancel_event(
    event_id: int,
    request: Request,
    reason: str = Body(default="", embed=True),
    user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> EventOut:
    try:
        event = EventService(repos, get_bus(request)).cancel(event_id, user.model, reason)
    except EventServiceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return EventOut.model_validate(event)


@router.get("/events/schedule/check")
def check_schedule(
    starts_at: datetime,
    ends_at: datetime,
    venue_id: Optional[int] = None,
    exclude_event_id: Optional[int] = None,
    _user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    """Calendar intelligence before an organiser commits to a slot."""
    if ends_at <= starts_at:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="ends_at must be after starts_at"
        )
    return EventService(repos).check_schedule(starts_at, ends_at, venue_id, exclude_event_id)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
@router.post("/events/{event_id}/register", response_model=RegistrationOut,
             status_code=status.HTTP_201_CREATED)
def register_for_event(
    event_id: int,
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> RegistrationOut:
    try:
        registration = RegistrationService(repos, get_bus(request)).register(
            event_id, user.model
        )
    except RegistrationError as exc:
        code = (status.HTTP_404_NOT_FOUND if "not found" in str(exc)
                else status.HTTP_409_CONFLICT)
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return RegistrationOut.model_validate(registration)


@router.delete("/events/{event_id}/register", response_model=RegistrationOut)
def cancel_registration(
    event_id: int,
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> RegistrationOut:
    try:
        registration = RegistrationService(repos, get_bus(request)).cancel(event_id, user.model)
    except RegistrationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return RegistrationOut.model_validate(registration)


@router.get("/events/{event_id}/roster")
def event_roster(
    event_id: int,
    user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    try:
        RegistrationService(repos).roster(event_id, user.model)
    except RegistrationError as exc:
        code = (status.HTTP_404_NOT_FOUND if "not found" in str(exc)
                else status.HTTP_403_FORBIDDEN)
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    rows = AttendanceService(repos).roster_with_attendance(event_id)
    return {
        "event_id": event_id,
        "total": len(rows),
        "checked_in": sum(1 for r in rows if r["checked_in"]),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Attendance
# --------------------------------------------------------------------------- #
@router.post("/events/check-in", response_model=AttendanceOut,
             status_code=status.HTTP_201_CREATED)
def check_in(
    payload: CheckInRequest,
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> AttendanceOut:
    service = AttendanceService(repos, get_bus(request))
    try:
        if payload.qr_token:
            attendance = service.check_in_by_qr(payload.qr_token, user.model)
        elif payload.event_id is not None:
            attendance = service.check_in_manual(
                payload.event_id, payload.user_id or user.id, user.model
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either qr_token or event_id",
            )
    except AttendanceError as exc:
        code = (status.HTTP_403_FORBIDDEN if "Only the organiser" in str(exc)
                else status.HTTP_409_CONFLICT if "Already" in str(exc)
                else status.HTTP_400_BAD_REQUEST)
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return AttendanceOut.model_validate(attendance)


@router.get("/events/{event_id}/live")
def event_live_status(event_id: int, repos: Repositories = Depends(get_repos)) -> dict:
    try:
        return AttendanceService(repos).live_status(event_id)
    except AttendanceError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/events/{event_id}/occupancy-series")
def occupancy_series(
    event_id: int,
    limit: int = Query(default=240, ge=1, le=2000),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return {"event_id": event_id, "points": AttendanceService(repos).series(event_id, limit)}


@router.post("/events/{event_id}/simulate-occupancy")
def simulate_occupancy(
    event_id: int,
    every_minutes: int = Query(default=5, ge=1, le=60),
    user: CurrentUser = Depends(require_organizer),
    repos: Repositories = Depends(get_repos),
) -> dict:
    """Development aid: backfill a realistic occupancy curve for a venue."""
    try:
        written = AttendanceService(repos).simulate_event_occupancy(
            event_id, every_minutes=every_minutes
        )
    except AttendanceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"event_id": event_id, "readings_written": written, "device_id": "simulator"}


# --------------------------------------------------------------------------- #
# Feedback
# --------------------------------------------------------------------------- #
@router.post("/events/{event_id}/feedback", response_model=FeedbackOut,
             status_code=status.HTTP_201_CREATED)
def submit_feedback(
    event_id: int,
    payload: FeedbackCreate,
    request: Request,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> FeedbackOut:
    try:
        feedback = FeedbackService(repos, get_bus(request)).submit(event_id, user.model, payload)
    except FeedbackError as exc:
        code = (status.HTTP_404_NOT_FOUND if "not found" in str(exc)
                else status.HTTP_409_CONFLICT if "already" in str(exc)
                else status.HTTP_403_FORBIDDEN)
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return FeedbackOut.model_validate(feedback)


@router.get("/events/{event_id}/feedback")
def feedback_analysis(event_id: int, repos: Repositories = Depends(get_repos)) -> dict:
    return FeedbackService(repos).event_analysis(event_id)
