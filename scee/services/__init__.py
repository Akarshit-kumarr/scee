"""Layer 3 - Microservices: one module per bounded context."""

from .analytics import AnalyticsService
from .attendance import AttendanceError, AttendanceService
from .auth import AuthError, AuthService
from .certificates import CertificateError, CertificateService
from .events import EventService, EventServiceError
from .feedback import FeedbackError, FeedbackService
from .ml import ModelRegistry, get_registry
from .notifications import NotificationService
from .registrations import RegistrationError, RegistrationService
from .reports import ReportService

__all__ = [
    "AnalyticsService", "AttendanceError", "AttendanceService", "AuthError",
    "AuthService", "CertificateError", "CertificateService", "EventService",
    "EventServiceError", "FeedbackError", "FeedbackService", "ModelRegistry",
    "NotificationService", "RegistrationError", "RegistrationService",
    "ReportService", "get_registry",
]
