"""API v1 router aggregation.

Each module maps to one service boundary from the microservices layer; the
gateway mounts this single router under /api/v1.
"""

from fastapi import APIRouter

from . import ai, analytics, auth, events

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(events.router)
api_router.include_router(ai.router)
api_router.include_router(analytics.router)

__all__ = ["api_router"]
