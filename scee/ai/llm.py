"""LLM adapter.

The synopsis names GPT-4o with a self-hosted Llama fallback. This module keeps
that pluggable and adds a third mode - `local` - which composes answers
extractively from retrieved context. `local` is the default so the system is
fully functional with no API key, no network and no GPU.

Every provider implements `complete(system, prompt, context) -> Completion`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol

from ..config import Settings, get_settings
from ..infrastructure.logging import get_logger

log = get_logger("scee.ai.llm")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    grounded: bool = True
    tokens_estimated: int = 0


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, prompt: str, context: str = "") -> Completion: ...


class LocalExtractiveProvider:
    """Deterministic, offline answer composer.

    It ranks sentences in the retrieved context against the question and
    stitches the best ones into a short answer. No generation, so it cannot
    hallucinate facts that are absent from the context - a useful property for
    an institutional assistant.
    """

    name = "local"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def complete(self, system: str, prompt: str, context: str = "") -> Completion:
        from ..data.vectorstore import tokenize

        if not context.strip():
            return Completion(
                text="I could not find this in the college event records. "
                     "Let me pass you to an event coordinator.",
                provider=self.name, model="extractive", grounded=False,
            )

        question_terms = set(tokenize(prompt))
        sentences = [s.strip() for s in _SENTENCE_RE.split(context) if len(s.strip()) > 15]
        if not sentences:
            sentences = [context.strip()]

        scored: list[tuple[float, int, str]] = []
        for position, sentence in enumerate(sentences):
            terms = set(tokenize(sentence))
            if not terms:
                continue
            overlap = len(question_terms & terms) / (len(question_terms) or 1)
            # Earlier sentences in the retrieved context rank slightly higher.
            scored.append((overlap - position * 0.01, position, sentence))

        scored.sort(key=lambda item: item[0], reverse=True)
        chosen = [s for score, _, s in scored[: self.max_sentences] if score > 0]
        if not chosen:
            chosen = sentences[: self.max_sentences]

        # Restore reading order so the answer flows like the source.
        order = {sentence: position for _, position, sentence in scored}
        chosen.sort(key=lambda s: order.get(s, 0))

        text = " ".join(chosen)
        return Completion(
            text=text, provider=self.name, model="extractive", grounded=True,
            tokens_estimated=len(text.split()),
        )


class AnthropicProvider:  # pragma: no cover - needs an API key
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-sonnet-5") -> None:
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, prompt: str, context: str = "") -> Completion:
        import httpx

        user_content = f"Context from college records:\n{context}\n\nQuestion: {prompt}" \
            if context else prompt
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 700,
                "system": system,
                "messages": [{"role": "user", "content": user_content}],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        text = "".join(block.get("text", "") for block in data.get("content", []))
        usage = data.get("usage", {})
        return Completion(
            text=text.strip(), provider=self.name, model=self.model, grounded=bool(context),
            tokens_estimated=int(usage.get("output_tokens", 0)),
        )


class OpenAIProvider:
    name = "openai"
    base_url = "https://api.openai.com/v1"
    extra_params: dict = {}

    def __init__(self, api_key: str, model: str = "gpt-4o") -> None:
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, prompt: str, context: str = "") -> Completion:
        import httpx

        user_content = f"Context from college records:\n{context}\n\nQuestion: {prompt}" \
            if context else prompt
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "max_tokens": 700,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                ],
                **self.extra_params,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        return Completion(
            text=text.strip(), provider=self.name, model=self.model, grounded=bool(context),
            tokens_estimated=int(data.get("usage", {}).get("completion_tokens", 0)),
        )


class SambaNovaProvider(OpenAIProvider):
    """SambaNova Cloud, which exposes an OpenAI-compatible chat API."""

    name = "sambanova"
    base_url = "https://api.sambanova.ai/v1"
    # Answers must stay close to the retrieved records.
    extra_params = {"temperature": 0.1}


def build_provider(settings: Optional[Settings] = None) -> LLMProvider:
    settings = settings or get_settings()
    provider = (settings.llm_provider or "local").lower()

    if provider in {"anthropic", "claude"} and settings.llm_api_key:
        return AnthropicProvider(settings.llm_api_key, settings.llm_model or "claude-sonnet-5")
    if provider in {"openai", "gpt"} and settings.llm_api_key:
        return OpenAIProvider(settings.llm_api_key, settings.llm_model or "gpt-4o")
    if provider == "sambanova" and settings.llm_api_key:
        return SambaNovaProvider(
            settings.llm_api_key, settings.llm_model or "Meta-Llama-3.3-70B-Instruct"
        )
    if provider not in {"local", ""}:
        log.warning("LLM provider %r requested without an API key; using local extractive mode",
                    provider)
    return LocalExtractiveProvider()


class ResilientProvider:
    """Wraps a remote provider and falls back to local extraction on failure."""

    def __init__(self, primary: LLMProvider, fallback: Optional[LLMProvider] = None) -> None:
        self.primary = primary
        self.fallback = fallback or LocalExtractiveProvider()
        self.name = primary.name

    def complete(self, system: str, prompt: str, context: str = "") -> Completion:
        try:
            return self.primary.complete(system, prompt, context)
        except Exception as exc:  # pragma: no cover - network failure path
            log.warning("LLM provider %s failed (%s); falling back to local", self.name, exc)
            return self.fallback.complete(system, prompt, context)
