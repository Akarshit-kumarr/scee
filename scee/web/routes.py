"""Layer 1 - Presentation.

Server-rendered shells plus a small vanilla-JS front end that talks to the same
/api/v1 surface any mobile client would use. No npm build step, so the UI runs
wherever Python runs.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..config import PACKAGE_DIR
from ..data.repositories import Repositories
from ..gateway.deps import CurrentUser, get_repos, optional_user

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(PACKAGE_DIR / "web" / "templates"))


def _context(request: Request, user: Optional[CurrentUser], **extra) -> dict:
    return {
        "request": request,
        "user": user.model if user else None,
        "role": user.role if user else None,
        **extra,
    }


@router.get("/", response_class=HTMLResponse)
def home(request: Request, user: Optional[CurrentUser] = Depends(optional_user)):
    if user is not None:
        target = "/admin" if user.role == "admin" else (
            "/organizer" if user.role == "organizer" else "/dashboard"
        )
        return RedirectResponse(target, status_code=303)
    return templates.TemplateResponse(request, "landing.html", _context(request, None))


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html", _context(request, None))


@router.get("/dashboard", response_class=HTMLResponse)
def student_dashboard(request: Request, user: Optional[CurrentUser] = Depends(optional_user)):
    if user is None:
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse(request, "dashboard.html", _context(request, user))


@router.get("/events", response_class=HTMLResponse)
def events_page(
    request: Request,
    user: Optional[CurrentUser] = Depends(optional_user),
    repos: Repositories = Depends(get_repos),
):
    return templates.TemplateResponse(
        request, "events.html",
        _context(
            request, user,
            categories=sorted(repos.events.categories()),
            departments=sorted(d for d in repos.events.departments() if d),
        ),
    )


@router.get("/events/{event_id}", response_class=HTMLResponse)
def event_page(
    event_id: int, request: Request, user: Optional[CurrentUser] = Depends(optional_user)
):
    return templates.TemplateResponse(
        request, "event_detail.html", _context(request, user, event_id=event_id)
    )


@router.get("/organizer", response_class=HTMLResponse)
def organizer_console(
    request: Request,
    user: Optional[CurrentUser] = Depends(optional_user),
    repos: Repositories = Depends(get_repos),
):
    if user is None:
        return RedirectResponse("/login", status_code=303)
    if user.role not in ("organizer", "admin"):
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse(
        request, "organizer.html",
        _context(request, user, venues=list(repos.venues.list())),
    )


@router.get("/admin", response_class=HTMLResponse)
def admin_portal(request: Request, user: Optional[CurrentUser] = Depends(optional_user)):
    if user is None:
        return RedirectResponse("/login", status_code=303)
    if user.role != "admin":
        return RedirectResponse("/dashboard", status_code=303)
    return templates.TemplateResponse(request, "admin.html", _context(request, user))


@router.get("/verify", response_class=HTMLResponse)
def verify_page(request: Request, serial: str = ""):
    """Public certificate verification - deliberately requires no sign-in."""
    return templates.TemplateResponse(
        request, "verify.html", _context(request, None, serial=serial)
    )


@router.get("/architecture", response_class=HTMLResponse)
def architecture_page(request: Request, user: Optional[CurrentUser] = Depends(optional_user)):
    """Live view of the five-layer architecture and which parts are running."""
    return templates.TemplateResponse(request, "architecture.html", _context(request, user))
