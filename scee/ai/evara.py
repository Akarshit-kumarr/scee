"""Evara - the retrieval-augmented virtual event assistant.

Pipeline, matching the synopsis:

  1. classify intent (events, registration, schedule, venue, certificate, policy)
  2. retrieve grounded context from the vector index over event records,
     FAQs, venue maps, speaker profiles and college policies
  3. compose an answer with the configured LLM provider, constrained to that
     context
  4. score confidence; below the threshold, escalate to a human coordinator
     instead of guessing

Multilingual support: the synopsis lists English, Hindi, Tamil, Telugu, Marathi
and Bengali. Retrieval and answer composition run in English; `LANGUAGES` holds
the localised escalation and fallback strings actually shipped. Full answer
translation needs a translation provider - `translate_hook` is where it plugs in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional, Sequence

from ..data.models import Event, KnowledgeDoc
from ..data.vectorstore import Document, LocalVectorIndex, Match, tokenize
from .llm import Completion, LLMProvider, LocalExtractiveProvider

SYSTEM_PROMPT = (
    "You are Evara, the virtual event assistant for a college campus. "
    "Answer only from the provided college records. Be concise and specific: "
    "name the event, date, time and venue when they are relevant. "
    "If the records do not contain the answer, say so plainly and offer to "
    "connect the student to an event coordinator. Never invent dates, venues, "
    "fees or speaker names."
)

# Calibration of the retrieval score into a 0-1 confidence.
#
# Measured on this corpus: a query whose answer is present scores 0.23-0.55 on
# the raw composite, while an off-topic query shares no vocabulary and returns
# no matches at all (raw 0.0). Dividing by CONFIDENCE_SCALE puts a solid match
# near 0.5-1.0 and keeps the separation wide.
CONFIDENCE_SCALE = 0.45
CONFIDENCE_THRESHOLD = 0.35

# Minimum share of the question's content words that the best-matching passage
# must actually contain.
#
# Cosine similarity alone rewards a strong match on a single term: "who won the
# 1998 football world cup" hits the Football Tournament record on "football"
# and nothing else, scoring high enough to look confident while answering a
# question nobody asked. Requiring a third of the query's terms to be present
# rejects that class of false positive without touching genuine questions,
# which typically cover half their terms or better.
MIN_QUERY_COVERAGE = 0.34

LANGUAGES: dict[str, dict[str, str]] = {
    "en": {
        "name": "English",
        "escalate": "I am not confident about this one. I have flagged it for an event "
                    "coordinator, who will follow up with you.",
        "greeting": "Hi, I am Evara. Ask me about events, registration, venues or certificates.",
    },
    "hi": {
        "name": "Hindi",
        "escalate": "मुझे इसका सही उत्तर नहीं पता। मैंने इसे इवेंट कोऑर्डिनेटर को भेज दिया है, "
                    "वे आपसे संपर्क करेंगे।",
        "greeting": "नमस्ते, मैं Evara हूँ। कार्यक्रम, रजिस्ट्रेशन, स्थान या प्रमाणपत्र के बारे में पूछें।",
    },
    "ta": {
        "name": "Tamil",
        "escalate": "இதற்கு எனக்கு உறுதியான பதில் தெரியவில்லை. நிகழ்வு ஒருங்கிணைப்பாளருக்கு "
                    "அறிவித்துள்ளேன்.",
        "greeting": "வணக்கம், நான் Evara. நிகழ்வுகள், பதிவு, இடம் பற்றி கேளுங்கள்.",
    },
    "te": {
        "name": "Telugu",
        "escalate": "దీనికి నాకు స్పష్టమైన సమాధానం తెలియదు. ఈవెంట్ కోఆర్డినేటర్‌కు తెలియజేశాను.",
        "greeting": "నమస్కారం, నేను Evara. ఈవెంట్లు, రిజిస్ట్రేషన్ గురించి అడగండి.",
    },
    "mr": {
        "name": "Marathi",
        "escalate": "याचे नक्की उत्तर मला माहीत नाही. मी हे इव्हेंट समन्वयकाकडे पाठवले आहे.",
        "greeting": "नमस्कार, मी Evara. कार्यक्रम, नोंदणी याबद्दल विचारा.",
    },
    "bn": {
        "name": "Bengali",
        "escalate": "এটির সঠিক উত্তর আমার জানা নেই। আমি এটি ইভেন্ট কোঅর্ডিনেটরকে জানিয়েছি।",
        "greeting": "নমস্কার, আমি Evara। ইভেন্ট, রেজিস্ট্রেশন সম্পর্কে জিজ্ঞাসা করুন।",
    },
}

# --------------------------------------------------------------------------- #
# Intent classification (keyword rules - transparent and debuggable)
# --------------------------------------------------------------------------- #
INTENTS: dict[str, tuple[str, ...]] = {
    "registration": ("register", "registration", "sign up", "signup", "enroll", "slot",
                     "seat", "waitlist", "cancel", "spot", "join"),
    "schedule": ("when", "date", "time", "timing", "schedule", "today", "tomorrow",
                 "this week", "next week", "upcoming", "deadline", "start", "agenda"),
    "venue": ("where", "venue", "hall", "auditorium", "room", "location", "directions",
              "map", "block", "building", "parking", "reach"),
    "certificate": ("certificate", "certification", "proof", "credential", "verify",
                    "download"),
    "fee": ("fee", "fees", "price", "cost", "payment", "pay", "refund", "charge", "free"),
    "policy": ("policy", "rule", "rules", "allowed", "eligibility", "eligible", "attendance",
               "privacy", "data", "consent", "dress", "code"),
    "discovery": ("event", "events", "what", "recommend", "suggest", "interesting", "any",
                  "happening", "fest", "workshop", "hackathon", "competition"),
}

_GREETINGS = {"hi", "hello", "hey", "namaste", "good morning", "good evening", "yo"}


@dataclass
class RetrievedSource:
    kind: str
    title: str
    ref_id: Optional[int]
    score: float
    text: str = ""


@dataclass
class EvaraAnswer:
    answer: str
    confidence: float
    escalated: bool
    intent: str
    sources: list[RetrievedSource] = field(default_factory=list)
    suggested_actions: list[str] = field(default_factory=list)
    generated_by: str = "local"
    language: str = "en"


def classify_intent(message: str) -> str:
    text = (message or "").lower().strip()
    if text in _GREETINGS or any(text.startswith(g + " ") for g in _GREETINGS):
        return "greeting"
    scores: dict[str, int] = {}
    for intent, keywords in INTENTS.items():
        hits = sum(1 for keyword in keywords if keyword in text)
        if hits:
            scores[intent] = hits
    if not scores:
        return "general"
    return max(scores.items(), key=lambda kv: kv[1])[0]


class EvaraAssistant:
    """Builds its own retrieval corpus from events plus knowledge documents."""

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        *,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        translate_hook: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.provider = provider or LocalExtractiveProvider()
        self.index = LocalVectorIndex()
        self.threshold = confidence_threshold
        self.translate_hook = translate_hook
        self._titles: dict[str, str] = {}
        self.indexed_at: Optional[datetime] = None

    # -- corpus ------------------------------------------------------------- #
    def index_corpus(
        self, events: Sequence[Event], docs: Sequence[KnowledgeDoc], now: Optional[datetime] = None
    ) -> "EvaraAssistant":
        self.index.clear()
        self._titles.clear()
        documents: list[Document] = []

        for event in events:
            doc_id = f"event:{event.id}"
            documents.append(
                Document(doc_id=doc_id, text=self._event_passage(event),
                         metadata={"kind": "event", "ref_id": event.id,
                                   "category": event.category})
            )
            self._titles[doc_id] = event.title

        for doc in docs:
            doc_id = f"doc:{doc.id}"
            documents.append(
                Document(doc_id=doc_id, text=f"{doc.title}. {doc.body}",
                         metadata={"kind": doc.doc_type, "ref_id": doc.id})
            )
            self._titles[doc_id] = doc.title

        self.index.upsert(documents)
        self.indexed_at = now or datetime.utcnow()
        return self

    @staticmethod
    def _event_passage(event: Event) -> str:
        """One self-contained paragraph per event - the retrieval unit."""
        venue = event.venue.name if event.venue else "venue to be announced"
        building = f" ({event.venue.building})" if event.venue and event.venue.building else ""
        fee = f"Entry fee is {event.price:.0f} rupees." if event.is_paid else "Entry is free."
        certificate = (
            "A participation certificate is issued after verified attendance."
            if event.issues_certificate else "No certificate is issued for this event."
        )
        speaker = f" The speaker is {event.speaker}." if event.speaker else ""
        return (
            f"{event.title} is a {event.category} event organised by the "
            f"{event.department or 'college'} department. {event.description} "
            f"It starts on {event.starts_at:%d %B %Y at %I:%M %p} and ends at "
            f"{event.ends_at:%I:%M %p}. The venue is {venue}{building}. "
            f"Capacity is {event.capacity} seats. {fee}{speaker} {certificate} "
            f"Status is {event.status}. Tags: {', '.join(event.tags or []) or 'none'}."
        )

    # -- answering ---------------------------------------------------------- #
    def answer(
        self,
        message: str,
        *,
        language: str = "en",
        top_k: int = 4,
        user_name: Optional[str] = None,
    ) -> EvaraAnswer:
        language = language if language in LANGUAGES else "en"
        intent = classify_intent(message)

        if intent == "greeting":
            greeting = LANGUAGES[language]["greeting"]
            if user_name and language == "en":
                greeting = f"Hi {user_name.split()[0]}, I am Evara. " \
                           "Ask me about events, registration, venues or certificates."
            return EvaraAnswer(
                answer=greeting, confidence=1.0, escalated=False, intent=intent,
                suggested_actions=["Show me events this week", "What are my registrations?"],
                generated_by="rule", language=language,
            )

        matches = self.index.query(message, top_k=top_k)
        confidence = self._confidence(matches)
        coverage = self._query_coverage(message, matches)

        if not matches or confidence < self.threshold or coverage < MIN_QUERY_COVERAGE:
            return EvaraAnswer(
                answer=LANGUAGES[language]["escalate"],
                confidence=round(confidence, 3), escalated=True, intent=intent,
                sources=[], suggested_actions=["Talk to a coordinator", "Browse all events"],
                generated_by="escalation", language=language,
            )

        context = "\n\n".join(match.text for match in matches)
        completion: Completion = self.provider.complete(SYSTEM_PROMPT, message, context)

        answer_text = completion.text.strip() or LANGUAGES[language]["escalate"]
        if language != "en" and self.translate_hook is not None:
            answer_text = self.translate_hook(answer_text, language)

        return EvaraAnswer(
            answer=answer_text,
            confidence=round(confidence, 3),
            escalated=False,
            intent=intent,
            sources=[self._to_source(m) for m in matches],
            suggested_actions=self._actions(intent, matches),
            generated_by=completion.provider,
            language=language,
        )

    # -- internals ---------------------------------------------------------- #
    @staticmethod
    def _raw_score(matches: Sequence[Match]) -> float:
        """Top-match strength, nudged up when several passages agree."""
        if not matches:
            return 0.0
        top = matches[0].score
        agreement = (
            sum(m.score for m in matches[1:]) / (len(matches) - 1)
            if len(matches) > 1 else 0.0
        )
        return float(top * 0.8 + agreement * 0.4)

    @classmethod
    def _confidence(cls, matches: Sequence[Match]) -> float:
        """Calibrated 0-1 confidence (see CONFIDENCE_SCALE)."""
        return float(min(1.0, cls._raw_score(matches) / CONFIDENCE_SCALE))

    @staticmethod
    def _query_coverage(message: str, matches: Sequence[Match]) -> float:
        """Share of the question's content words present in the best match."""
        query_terms = set(tokenize(message))
        if not query_terms or not matches:
            return 0.0
        matched_terms = set(tokenize(matches[0].text))
        return len(query_terms & matched_terms) / len(query_terms)

    def _to_source(self, match: Match) -> RetrievedSource:
        return RetrievedSource(
            kind=str(match.metadata.get("kind", "document")),
            title=self._titles.get(match.doc_id, match.doc_id),
            ref_id=match.metadata.get("ref_id"),
            score=match.score,
            text=match.text[:400],
        )

    @staticmethod
    def _actions(intent: str, matches: Sequence[Match]) -> list[str]:
        event_ids = [m.metadata.get("ref_id") for m in matches
                     if m.metadata.get("kind") == "event"]
        actions: list[str] = []
        if intent == "registration" and event_ids:
            actions.append(f"Register for event #{event_ids[0]}")
        if intent in {"schedule", "discovery"}:
            actions.append("Show my recommended events")
        if intent == "certificate":
            actions.append("Open my certificates")
        if intent == "venue" and event_ids:
            actions.append(f"Show venue for event #{event_ids[0]}")
        actions.append("Ask something else")
        return actions[:3]

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "documents_indexed": len(self.index),
            "provider": getattr(self.provider, "name", "unknown"),
            "confidence_threshold": self.threshold,
            "languages": sorted(LANGUAGES),
            "indexed_at": self.indexed_at.isoformat() if self.indexed_at else None,
        }


def redact_pii(text: str) -> str:
    """Strip obvious identifiers before a turn is persisted for quality review."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text or "")
    text = re.sub(r"\b(?:\+?91[\s-]?)?[6-9]\d{9}\b", "[phone]", text)
    return text
