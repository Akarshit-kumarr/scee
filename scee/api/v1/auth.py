"""Auth and profile endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from ...data.repositories import Repositories
from ...data.schemas import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserOut,
    UserUpdate,
)
from ...gateway.deps import CurrentUser, client_ip, current_user, get_repos
from ...services.auth import AuthError, AuthService

router = APIRouter(prefix="/auth", tags=["auth"])

COOKIE_NAME = "scee_token"


def _set_cookie(response: Response, token: str, max_age: int) -> None:
    """Mirror the JWT into an HttpOnly cookie so the web pages can authenticate."""
    response.set_cookie(
        COOKIE_NAME, token, max_age=max_age, httponly=True, samesite="lax", path="/"
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    repos: Repositories = Depends(get_repos),
) -> TokenResponse:
    try:
        result = AuthService(repos).register(payload, ip=client_ip(request))
    except AuthError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    _set_cookie(response, result.access_token, result.expires_in)
    return result


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    repos: Repositories = Depends(get_repos),
) -> TokenResponse:
    try:
        result = AuthService(repos).login(payload, ip=client_ip(request))
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
        ) from exc
    _set_cookie(response, result.access_token, result.expires_in)
    return result


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response) -> Response:
    response.delete_cookie(COOKIE_NAME, path="/")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser = Depends(current_user)) -> UserOut:
    return UserOut.model_validate(user.model)


@router.patch("/me", response_model=UserOut)
def update_me(
    payload: UserUpdate,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> UserOut:
    updated = AuthService(repos).update_profile(user.model, payload)
    return UserOut.model_validate(updated)


@router.post("/me/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(
    body: dict,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> Response:
    try:
        AuthService(repos).change_password(
            user.model, str(body.get("current_password", "")), str(body.get("new_password", ""))
        )
    except (AuthError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- #
# DPDPA rights: access, portability and erasure
# --------------------------------------------------------------------------- #
@router.get("/me/export")
def export_my_data(
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    return AuthService(repos).export_my_data(user.model)


@router.delete("/me")
def delete_my_account(
    response: Response,
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
) -> dict:
    result = AuthService(repos).delete_my_account(user.model)
    response.delete_cookie(COOKIE_NAME, path="/")
    return result
