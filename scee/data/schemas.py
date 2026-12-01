"""Pydantic request/response contracts for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORM = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- #
# Auth and users
# --------------------------------------------------------------------------- #
class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: str = Field(max_length=190)
    password: str = Field(min_length=8, max_length=128)
    department: Optional[str] = None
    year: Optional[int] = Field(default=None, ge=1, le=6)
    registration_no: Optional[str] = None
    interests: list[str] = Field(default_factory=list)
    language: str = "en"

    @field_validator("email")
    @classmethod
    def _lower(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("invalid email address")
        return v


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: "UserOut"


class UserOut(BaseModel):
    model_config = ORM

    id: int
    name: str
    email: str
    role: str
    department: Optional[str] = None
    year: Optional[int] = None
    registration_no: Optional[str] = None
    interests: list[str] = Field(default_factory=list)
    language: str = "en"
    consent_analytics: bool = True


class UserUpdate(BaseModel):
    name: Optional[str] = None
    department: Optional[str] = None
    year: Optional[int] = Field(default=None, ge=1, le=6)
    interests: Optional[list[str]] = None
    language: Optional[str] = None
    consent_analytics: Optional[bool] = None


# --------------------------------------------------------------------------- #
# Venues and events
# --------------------------------------------------------------------------- #
class VenueOut(BaseModel):
    model_config = ORM

    id: int
    name: str
    building: Optional[str] = None
    capacity: int
    zones: list[str] = Field(default_factory=list)
    has_edge_device: bool = False


class EventCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = ""
    category: Literal["technical", "cultural", "sports", "academic", "workshop", "other"]
    tags: list[str] = Field(default_factory=list)
    department: Optional[str] = None
    speaker: Optional[str] = None
    event_format: Literal["in-person", "online", "hybrid"] = "in-person"
    venue_id: Optional[int] = None
    starts_at: datetime
    ends_at: datetime
    capacity: int = Field(default=100, ge=1, le=100_000)
    is_paid: bool = False
    price: float = Field(default=0.0, ge=0)
    status: Literal["draft", "published", "completed", "cancelled"] = "published"
    issues_certificate: bool = True

    @field_validator("ends_at")
    @classmethod
    def _end_after_start(cls, v: datetime, info):
        starts = info.data.get("starts_at")
        if starts and v <= starts:
            raise ValueError("ends_at must be after starts_at")
        return v


class EventUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[list[str]] = None
    department: Optional[str] = None
    speaker: Optional[str] = None
    venue_id: Optional[int] = None
    starts_at: Optional[datetime] = None
    ends_at: Optional[datetime] = None
    capacity: Optional[int] = Field(default=None, ge=1)
    is_paid: Optional[bool] = None
    price: Optional[float] = Field(default=None, ge=0)
    status: Optional[str] = None
    issues_certificate: Optional[bool] = None


class EventOut(BaseModel):
    model_config = ORM

    id: int
    title: str
    description: str
    category: str
    tags: list[str] = Field(default_factory=list)
    department: Optional[str] = None
    speaker: Optional[str] = None
    event_format: str
    organizer_id: int
    venue_id: Optional[int] = None
    starts_at: datetime
    ends_at: datetime
    capacity: int
    is_paid: bool
    price: float
    status: str
    issues_certificate: bool


class EventDetail(EventOut):
    venue: Optional[VenueOut] = None
    organizer_name: Optional[str] = None
    seats_taken: int = 0
    seats_available: int = 0
    waitlist_count: int = 0
    is_registered: bool = False
    registration_status: Optional[str] = None
    average_rating: Optional[float] = None


class RecommendationOut(BaseModel):
    event: EventOut
    score: float
    reasons: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Registrations / attendance
# --------------------------------------------------------------------------- #
class RegistrationOut(BaseModel):
    model_config = ORM

    id: int
    event_id: int
    user_id: int
    status: str
    waitlist_position: Optional[int] = None
    qr_token: str = ""
    created_at: datetime


class CheckInRequest(BaseModel):
    qr_token: Optional[str] = None
    event_id: Optional[int] = None
    user_id: Optional[int] = None
    method: Literal["qr", "manual", "vision"] = "qr"


class AttendanceOut(BaseModel):
    model_config = ORM

    id: int
    event_id: int
    user_id: int
    checked_in_at: datetime
    method: str


# --------------------------------------------------------------------------- #
# Feedback
# --------------------------------------------------------------------------- #
class FeedbackCreate(BaseModel):
    rating: int = Field(ge=1, le=5)
    comment: str = Field(default="", max_length=4000)


class FeedbackOut(BaseModel):
    model_config = ORM

    id: int
    event_id: int
    user_id: int
    rating: int
    comment: str
    sentiment_label: str
    sentiment_score: float
    aspects: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


# --------------------------------------------------------------------------- #
# Edge / computer vision
# --------------------------------------------------------------------------- #
class OccupancyIngest(BaseModel):
    """Payload an edge device posts - aggregate counts only, no imagery."""

    venue_id: int
    event_id: Optional[int] = None
    zone: str = "main"
    head_count: int = Field(ge=0, le=100_000)
    entries: int = Field(default=0, ge=0)
    exits: int = Field(default=0, ge=0)
    device_id: str = "edge-01"
    recorded_at: Optional[datetime] = None


class OccupancyOut(BaseModel):
    model_config = ORM

    id: int
    venue_id: int
    event_id: Optional[int]
    zone: str
    head_count: int
    density: float
    entries: int
    exits: int
    device_id: str
    recorded_at: datetime


# --------------------------------------------------------------------------- #
# Evara chatbot
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    language: str = "en"


class ChatSource(BaseModel):
    kind: str
    title: str
    ref_id: Optional[int] = None
    score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    confidence: float
    escalated: bool
    sources: list[ChatSource] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)
    generated_by: str = "local"


# --------------------------------------------------------------------------- #
# Analytics / reports
# --------------------------------------------------------------------------- #
class DashboardKpis(BaseModel):
    total_events: int
    upcoming_events: int
    live_events: int
    total_registrations: int
    total_attendance: int
    attendance_rate: float
    no_show_rate: float
    average_rating: Optional[float]
    sentiment_split: dict[str, int]
    engagement_score: float
    occupancy_percent: Optional[float]
    revenue: float


class ForecastOut(BaseModel):
    event_id: int
    predicted_attendance: int
    predicted_no_show_rate: float
    confidence: float
    capacity_utilisation: float
    recommended_waitlist: int
    method: str
    drivers: list[str] = Field(default_factory=list)


class ReportOut(BaseModel):
    event_id: int
    generated_at: datetime
    generated_by: str
    narrative: str
    payload: dict[str, Any]


TokenResponse.model_rebuild()
