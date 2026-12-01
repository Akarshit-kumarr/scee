"""AI endpoints: recommendations and the Evara assistant."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from ...ai.evara import redact_pii
from ...data.repositories import Repositories
from ...data.schemas import (
    ChatRequest,
    ChatResponse,
    ChatSource,
    EventOut,
    RecommendationOut,
)
from ...gateway.deps import CurrentUser, current_user, get_repos, optional_user
from ...services.ml import ModelRegistry

router = APIRouter(tags=["ai"])


def get_registry_dep(request: Request) -> ModelRegistry:
    registry: ModelRegistry = request.app.state.registry
    registry.refresh_if_stale()
    return registry


@router.get("/recommendations", response_model=list[RecommendationOut])
def recommendations(
    limit: int = Query(default=8, ge=1, le=30),
    user: CurrentUser = Depends(current_user),
    repos: Repositories = Depends(get_repos),
    registry: ModelRegistry = Depends(get_registry_dep),
) -> list[RecommendationOut]:
    """Personalised ranking over upcoming events."""
    candidates = list(repos.events.upcoming(limit=200))
    already = repos.registrations.user_event_ids(user.id)

    scored = registry.recommender.recommend(
        user.model, candidates,
        exclude_event_ids=already,
        user_history=already | repos.attendance.user_event_ids(user.id),
        top_k=limit,
    )
    return [
        RecommendationOut(
            event=EventOut.model_validate(item.event), score=item.score,
            reasons=item.reasons, components=item.components,
        )
        for item in scored
    ]


@router.get("/events/{event_id}/similar", response_model=list[RecommendationOut])
def similar_events(
    event_id: int,
    limit: int = Query(default=4, ge=1, le=12),
    registry: ModelRegistry = Depends(get_registry_dep),
) -> list[RecommendationOut]:
    return [
        RecommendationOut(
            event=EventOut.model_validate(item.event), score=item.score,
            reasons=item.reasons, components=item.components,
        )
        for item in registry.recommender.similar_events(event_id, top_k=limit)
    ]


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    user: Optional[CurrentUser] = Depends(optional_user),
    repos: Repositories = Depends(get_repos),
    registry: ModelRegistry = Depends(get_registry_dep),
) -> ChatResponse:
    """Ask Evara. Works anonymously; personalises the greeting when signed in."""
    language = payload.language or (user.model.language if user else "en")
    result = registry.evara.answer(
        payload.message, language=language,
        user_name=user.name if user else None,
    )

    # Conversations are logged with identifiers stripped, for quality review
    # and coordinator escalation.
    repos.chat.create(
        user_id=user.id if user else None,
        question=redact_pii(payload.message),
        answer=result.answer,
        confidence=result.confidence,
        escalated=result.escalated,
        sources=[{"kind": s.kind, "title": s.title, "ref_id": s.ref_id} for s in result.sources],
        language=result.language,
    )
    repos.commit()

    return ChatResponse(
        answer=result.answer,
        confidence=result.confidence,
        escalated=result.escalated,
        sources=[
            ChatSource(kind=s.kind, title=s.title, ref_id=s.ref_id, score=s.score)
            for s in result.sources
        ],
        suggested_actions=result.suggested_actions,
        generated_by=result.generated_by,
    )


@router.get("/chat/languages")
def chat_languages() -> dict:
    from ...ai.evara import LANGUAGES

    return {
        "supported": [{"code": code, "name": meta["name"]} for code, meta in LANGUAGES.items()],
        "note": "Retrieval runs in English; localised strings cover greetings and "
                "escalation. Full answer translation requires a translation provider.",
    }


@router.post("/models/refresh")
def refresh_models(
    user: CurrentUser = Depends(current_user),
    registry: ModelRegistry = Depends(get_registry_dep),
    repos: Repositories = Depends(get_repos),
) -> dict:
    if not user.is_organizer:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Model refresh requires the organizer role or higher",
        )
    return registry.refresh(repos)
