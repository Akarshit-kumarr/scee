"""Application factory - wires the five layers into one ASGI app.

    Layer 1  Presentation   : scee.web pages + static assets
    Layer 2  API Gateway    : middleware stack + /api/v1 router
    Layer 3  Microservices  : services instantiated per request; AI models and
                              the notification consumer live in app.state
    Layer 4  Data Platform  : SQLAlchemy engine, cache, vector index
    Layer 5  Infrastructure : logging, event bus, job scheduler
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api.v1 import api_router
from .config import PACKAGE_DIR, Settings, get_settings
from .data.db import get_engine, session_scope
from .data.models import Base
from .data.repositories import Repositories
from .gateway.ratelimit import (
    RateLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from .infrastructure.bus import TOPIC_MODEL_REFRESH, build_bus
from .infrastructure.cache import build_cache
from .infrastructure.logging import configure_logging, get_logger
from .infrastructure.scheduler import Scheduler
from .services.certificates import CertificateService
from .services.events import EventService
from .services.ml import ModelRegistry
from .services.notifications import NotificationService
from .services.reports import ReportService
from .web.routes import router as web_router

log = get_logger("scee.main")

DESCRIPTION = """
Smart College Event Ecosystem - an AI and analytics platform covering the full
event lifecycle: discovery, registration, intelligent assistance, attendance
monitoring and post-event evaluation.

**Demo sign-in** - password `scee12345` for all three:
`admin@niu.edu.in` (admin), `akarshit@niu.edu.in` (organizer),
`student01@niu.edu.in` (student).
"""


def _run_scheduled_jobs(app: FastAPI) -> None:
    """Register the background jobs described in the synopsis."""
    scheduler: Scheduler = app.state.scheduler
    bus = app.state.bus
    notifications: NotificationService = app.state.notifications
    registry: ModelRegistry = app.state.registry

    def refresh_models() -> None:
        bus.publish(TOPIC_MODEL_REFRESH, {"source": "scheduler"})

    def complete_events() -> None:
        with session_scope() as session:
            repos = Repositories(session)
            if EventService(repos, bus).complete_due_events():
                registry.mark_stale()

    def issue_certificates() -> None:
        with session_scope() as session:
            CertificateService(Repositories(session), bus).issue_for_completed_events()

    def build_reports() -> None:
        with session_scope() as session:
            ReportService(Repositories(session), registry).build_for_completed_events(limit=20)

    scheduler.add("model-refresh", 300, refresh_models, run_immediately=False)
    scheduler.add("complete-events", 600, complete_events)
    scheduler.add("event-reminders", 900, lambda: notifications.send_event_reminders(24))
    scheduler.add("issue-certificates", 900, issue_certificates)
    scheduler.add("post-event-reports", 1800, build_reports)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings

    # Layer 4: schema.
    Base.metadata.create_all(get_engine())

    # Layer 5: bus and consumers.
    app.state.bus.start()
    app.state.notifications.subscribe()
    app.state.registry.subscribe(app.state.bus)

    # Layer 3: first model fit.
    try:
        app.state.registry.refresh()
    except Exception:
        log.exception("initial model refresh failed; models will fit on first use")

    _run_scheduled_jobs(app)
    app.state.scheduler.start()

    log.info(
        "SCEE %s ready on http://%s:%d (env=%s, llm=%s)",
        __version__, settings.host, settings.port, settings.env,
        getattr(app.state.registry.evara.provider, "name", "local"),
    )
    try:
        yield
    finally:
        app.state.scheduler.stop()
        app.state.bus.stop()
        log.info("SCEE shut down cleanly")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Smart College Event Ecosystem",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # --- shared state (one instance per process) --------------------------- #
    app.state.settings = settings
    app.state.cache = build_cache(settings.cache_url)
    app.state.bus = build_bus(settings.bus_url)
    app.state.registry = ModelRegistry(settings)
    app.state.notifications = NotificationService(app.state.bus)
    app.state.scheduler = Scheduler()

    # --- Layer 2: gateway middleware (outermost first) --------------------- #
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, limit_per_minute=settings.rate_limit_per_minute)
    app.add_middleware(RequestContextMiddleware, api_version="v1")

    # --- Layer 2: versioned API -------------------------------------------- #
    app.include_router(api_router, prefix=settings.api_prefix)

    # --- Layer 1: presentation --------------------------------------------- #
    app.mount(
        "/static", StaticFiles(directory=str(PACKAGE_DIR / "web" / "static")), name="static"
    )
    app.include_router(web_router)

    # --- operational endpoints --------------------------------------------- #
    @app.get("/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok", "version": __version__, "env": settings.env}

    @app.get("/ready", tags=["ops"])
    def ready() -> JSONResponse:
        """Readiness probe - verifies the database answers and models are fitted."""
        from sqlalchemy import text

        checks = {}
        try:
            with get_engine().connect() as connection:
                connection.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception as exc:  # pragma: no cover
            checks["database"] = f"error: {exc}"

        registry: ModelRegistry = app.state.registry
        checks["models"] = "ok" if registry.last_refresh else "not-fitted"
        checks["bus"] = "ok"
        healthy = all(value == "ok" for value in checks.values())
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"ready": healthy, "checks": checks},
        )

    @app.exception_handler(500)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    return app


app = create_app()


def run() -> None:  # pragma: no cover
    """Console entry point: `python -m scee.main`."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "scee.main:app", host=settings.host, port=settings.port,
        reload=not settings.is_production, log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    run()
