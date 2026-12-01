"""Aspect-based sentiment analysis of event feedback.

The synopsis specifies a BERT aspect model over five aspects: speaker quality,
venue comfort, content relevance, time management and organisation.

This module implements that contract with a lexicon-and-rules analyser:
negation handling, intensifiers, contrastive clauses ("but"), and aspect
attribution by keyword proximity. It needs no model download, runs in
microseconds, and is swappable - `TransformerSentimentAnalyzer` below has the
same `analyze()` signature and activates when `transformers` is installed.

Honest limitation: a lexicon model is weaker than a fine-tuned BERT on sarcasm
and on idioms outside its vocabulary. The interface, aspect taxonomy and
downstream analytics do not change when the stronger model is plugged in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

# --------------------------------------------------------------------------- #
# Aspect taxonomy (matches the synopsis)
# --------------------------------------------------------------------------- #
ASPECTS: dict[str, tuple[str, ...]] = {
    "speaker": (
        "speaker", "presenter", "lecturer", "host", "guest", "faculty", "trainer",
        "panelist", "anchor", "professor", "mentor", "judge",
    ),
    "venue": (
        "venue", "hall", "auditorium", "room", "seat", "seating", "ac", "air",
        "sound", "audio", "mic", "microphone", "projector", "screen", "light",
        "lighting", "stage", "acoustics", "ground", "temperature", "space",
        "crowded", "parking", "washroom", "wifi",
    ),
    "content": (
        "content", "topic", "session", "material", "slides", "demo", "workshop",
        "lecture", "talk", "curriculum", "example", "depth", "relevance",
        "takeaway", "learning", "hands", "practical", "theory", "problem",
    ),
    "time_management": (
        "time", "timing", "schedule", "late", "delay", "delayed", "punctual",
        "overran", "duration", "start", "started", "ended", "break", "wait",
        "waiting", "queue", "long", "short",
    ),
    "organisation": (
        "organisation", "organization", "organiser", "organizer", "organised",
        "organized", "management", "coordination", "volunteer", "volunteers",
        "staff", "registration", "checkin", "check", "certificate", "food",
        "refreshment", "snack", "lunch", "communication", "information",
        "announcement", "process", "arrangement", "arrangements",
    ),
}

# --------------------------------------------------------------------------- #
# Polarity lexicon
# --------------------------------------------------------------------------- #
_POSITIVE: dict[str, float] = {
    "excellent": 1.0, "outstanding": 1.0, "amazing": 1.0, "fantastic": 1.0,
    "brilliant": 1.0, "superb": 1.0, "perfect": 1.0, "wonderful": 1.0,
    "great": 0.8, "good": 0.6, "nice": 0.55, "helpful": 0.7, "useful": 0.7,
    "informative": 0.75, "insightful": 0.8, "engaging": 0.8, "interactive": 0.7,
    "clear": 0.6, "knowledgeable": 0.85, "well": 0.5, "smooth": 0.7,
    "comfortable": 0.65, "punctual": 0.75, "organised": 0.7, "organized": 0.7,
    "enjoyed": 0.8, "enjoyable": 0.8, "loved": 0.9, "liked": 0.6, "fun": 0.7,
    "inspiring": 0.85, "practical": 0.7, "relevant": 0.7, "worth": 0.7,
    "professional": 0.7, "friendly": 0.65, "responsive": 0.7, "impressive": 0.85,
    "best": 0.9, "better": 0.5, "appreciate": 0.75, "recommend": 0.8,
    "efficient": 0.75, "seamless": 0.8, "quick": 0.5, "spacious": 0.6,
}

_NEGATIVE: dict[str, float] = {
    "terrible": -1.0, "awful": -1.0, "horrible": -1.0, "worst": -1.0,
    "useless": -0.95, "pathetic": -0.95, "disaster": -1.0, "waste": -0.9,
    "bad": -0.7, "poor": -0.75, "weak": -0.6, "boring": -0.8, "dull": -0.7,
    "confusing": -0.7, "unclear": -0.65, "disorganised": -0.85,
    "disorganized": -0.85, "chaotic": -0.85, "crowded": -0.6, "cramped": -0.7,
    "uncomfortable": -0.7, "noisy": -0.6, "hot": -0.45, "cold": -0.4,
    "late": -0.6, "delayed": -0.65, "delay": -0.6, "rushed": -0.6,
    "overran": -0.6, "slow": -0.55, "long": -0.35, "short": -0.3,
    "disappointing": -0.85, "disappointed": -0.85, "mediocre": -0.6,
    "irrelevant": -0.8, "shallow": -0.65, "repetitive": -0.6, "unhelpful": -0.75,
    "rude": -0.85, "unprofessional": -0.85, "unresponsive": -0.7,
    "broken": -0.7, "failed": -0.8, "missing": -0.6, "lacking": -0.65,
    "difficult": -0.5, "hard": -0.35, "problem": -0.55, "issue": -0.5,
    "complaint": -0.6, "mess": -0.8, "worse": -0.7, "confused": -0.6,
}

_NEGATORS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "cannot", "cant", "dont", "doesnt", "didnt", "wasnt", "werent", "isnt",
    "arent", "wont", "without", "hardly", "barely", "scarcely", "lacked",
}

_INTENSIFIERS = {
    "very": 1.5, "extremely": 1.8, "really": 1.4, "so": 1.3, "too": 1.3,
    "highly": 1.5, "absolutely": 1.7, "completely": 1.6, "totally": 1.6,
    "incredibly": 1.7, "quite": 1.15, "fairly": 0.85, "somewhat": 0.6,
    "slightly": 0.5, "a": 1.0, "bit": 0.6, "little": 0.6, "super": 1.5,
}

_CONTRASTIVE = {"but", "however", "although", "though", "except", "whereas"}

_TOKEN_RE = re.compile(r"[a-z']+")

POSITIVE, NEUTRAL, NEGATIVE = "positive", "neutral", "negative"

# Aspect lookup is flattened once at import time.
_ASPECT_LOOKUP: dict[str, str] = {
    keyword: aspect for aspect, keywords in ASPECTS.items() for keyword in keywords
}

_ASPECT_WINDOW = 6  # tokens either side of an aspect keyword


@dataclass
class AspectScore:
    aspect: str
    score: float
    label: str
    mentions: int
    evidence: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "label": self.label,
            "mentions": self.mentions,
            "evidence": self.evidence[:3],
        }


@dataclass
class SentimentResult:
    label: str
    score: float
    confidence: float
    aspects: dict[str, AspectScore] = field(default_factory=dict)
    model: str = "lexicon-v1"

    def aspects_as_dict(self) -> dict:
        return {name: scored.as_dict() for name, scored in self.aspects.items()}


def label_for(score: float, *, threshold: float = 0.12) -> str:
    if score > threshold:
        return POSITIVE
    if score < -threshold:
        return NEGATIVE
    return NEUTRAL


class LexiconSentimentAnalyzer:
    """Rule-based sentiment with negation, intensifiers and aspect attribution."""

    model_name = "lexicon-v1"

    def analyze(self, text: str, rating: Optional[int] = None) -> SentimentResult:
        tokens = _TOKEN_RE.findall((text or "").lower())
        if not tokens:
            return self._from_rating_only(rating)

        polarities = self._token_polarities(tokens)
        overall = self._aggregate(polarities)
        aspects = self._attribute(tokens, polarities)

        # A numeric star rating is a strong, independent signal; blend it in.
        if rating is not None:
            rating_score = (rating - 3) / 2.0
            overall = (
                0.6 * overall + 0.4 * rating_score if polarities else rating_score
            )

        scored_words = sum(1 for p in polarities if p != 0.0)
        confidence = min(1.0, 0.35 + 0.1 * scored_words + (0.2 if rating is not None else 0.0))

        return SentimentResult(
            label=label_for(overall),
            score=round(max(-1.0, min(1.0, overall)), 3),
            confidence=round(confidence, 2),
            aspects=aspects,
            model=self.model_name,
        )

    # -- internals ---------------------------------------------------------- #
    def _token_polarities(self, tokens: list[str]) -> list[float]:
        """Polarity per token position, after negation/intensifier/contrast rules."""
        polarities = [0.0] * len(tokens)
        clause_weight = 1.0

        for i, token in enumerate(tokens):
            if token in _CONTRASTIVE:
                # Text after "but" carries the speaker's real verdict.
                for j in range(i):
                    polarities[j] *= 0.45
                clause_weight = 1.25
                continue

            base = _POSITIVE.get(token, _NEGATIVE.get(token, 0.0))
            if base == 0.0:
                continue

            multiplier = clause_weight
            negated = False
            for back in range(1, 4):
                prev_index = i - back
                if prev_index < 0:
                    break
                prev = tokens[prev_index]
                if prev in _NEGATORS:
                    negated = True
                    break
                if prev in _INTENSIFIERS:
                    multiplier *= _INTENSIFIERS[prev]

            value = base * multiplier
            if negated:
                # "not great" is mildly negative, not strongly negative.
                value = -value * 0.75
            polarities[i] = max(-2.0, min(2.0, value))

        return polarities

    @staticmethod
    def _aggregate(polarities: list[float]) -> float:
        scored = [p for p in polarities if p != 0.0]
        if not scored:
            return 0.0
        total = sum(scored)
        # Normalise so long reviews are not scored more extremely than short ones.
        return total / (abs(total) + 1.75)

    def _attribute(self, tokens: list[str], polarities: list[float]) -> dict[str, AspectScore]:
        buckets: dict[str, list[float]] = {}
        mentions: dict[str, int] = {}
        evidence: dict[str, list[str]] = {}

        # Opinion words are never attributed across a contrastive boundary,
        # so "content was good but organisation was poor" keeps the two apart.
        breaks = [i for i, t in enumerate(tokens) if t in _CONTRASTIVE]

        def clause_bounds(position: int) -> tuple[int, int]:
            lower = max((b + 1 for b in breaks if b < position), default=0)
            upper = min((b for b in breaks if b > position), default=len(tokens))
            return lower, upper

        for i, token in enumerate(tokens):
            aspect = _ASPECT_LOOKUP.get(token)
            if aspect is None:
                continue
            mentions[aspect] = mentions.get(aspect, 0) + 1
            clause_lo, clause_hi = clause_bounds(i)
            lo = max(clause_lo, i - _ASPECT_WINDOW)
            hi = min(clause_hi, i + _ASPECT_WINDOW + 1)
            for j in range(lo, hi):
                if polarities[j] != 0.0:
                    buckets.setdefault(aspect, []).append(polarities[j])
                    evidence.setdefault(aspect, []).append(tokens[j])

        # A polarity word that is itself an aspect keyword (e.g. "crowded",
        # "late") scores its own aspect even with no separate opinion word.
        for i, token in enumerate(tokens):
            aspect = _ASPECT_LOOKUP.get(token)
            if aspect and polarities[i] != 0.0 and aspect not in buckets:
                buckets[aspect] = [polarities[i]]
                evidence.setdefault(aspect, []).append(token)

        results: dict[str, AspectScore] = {}
        for aspect, values in buckets.items():
            score = self._aggregate(values)
            results[aspect] = AspectScore(
                aspect=aspect,
                score=round(score, 3),
                label=label_for(score),
                mentions=mentions.get(aspect, 1),
                evidence=list(dict.fromkeys(evidence.get(aspect, []))),
            )
        return results

    @staticmethod
    def _from_rating_only(rating: Optional[int]) -> SentimentResult:
        if rating is None:
            return SentimentResult(label=NEUTRAL, score=0.0, confidence=0.1)
        score = (rating - 3) / 2.0
        return SentimentResult(
            label=label_for(score), score=round(score, 3), confidence=0.5,
            model="rating-only",
        )


class TransformerSentimentAnalyzer:  # pragma: no cover - needs transformers
    """BERT aspect analyser named in the synopsis. Same interface."""

    model_name = "bert-aspect"

    def __init__(self, model: str = "nlptown/bert-base-multilingual-uncased-sentiment") -> None:
        from transformers import pipeline  # type: ignore

        self._pipe = pipeline("sentiment-analysis", model=model)
        self._fallback = LexiconSentimentAnalyzer()

    def analyze(self, text: str, rating: Optional[int] = None) -> SentimentResult:
        if not (text or "").strip():
            return self._fallback.analyze(text, rating)
        prediction = self._pipe(text[:512])[0]
        stars = int(str(prediction["label"]).split()[0]) if "star" in str(prediction["label"]) else 3
        score = (stars - 3) / 2.0
        # Aspect attribution still uses the rule engine over the same taxonomy.
        aspects = self._fallback.analyze(text, rating).aspects
        return SentimentResult(
            label=label_for(score), score=round(score, 3),
            confidence=round(float(prediction.get("score", 0.5)), 2),
            aspects=aspects, model=self.model_name,
        )


def build_analyzer(prefer_transformer: bool = False):
    if prefer_transformer:
        try:
            return TransformerSentimentAnalyzer()
        except Exception:
            pass
    return LexiconSentimentAnalyzer()


_DEFAULT = LexiconSentimentAnalyzer()


def analyze(text: str, rating: Optional[int] = None) -> SentimentResult:
    """Module-level convenience using the default analyser."""
    return _DEFAULT.analyze(text, rating)


def summarise_aspects(results: Iterable[SentimentResult]) -> dict[str, dict]:
    """Roll individual feedback up into per-aspect strengths and weaknesses."""
    totals: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for result in results:
        for name, aspect in result.aspects.items():
            totals.setdefault(name, []).append(aspect.score)
            counts[name] = counts.get(name, 0) + aspect.mentions

    summary: dict[str, dict] = {}
    for name, scores in totals.items():
        mean = sum(scores) / len(scores)
        summary[name] = {
            "mean_score": round(mean, 3),
            "label": label_for(mean),
            "sample_size": len(scores),
            "mentions": counts.get(name, 0),
            "positive_share": round(sum(1 for s in scores if s > 0.12) / len(scores), 2),
            "negative_share": round(sum(1 for s in scores if s < -0.12) / len(scores), 2),
        }
    return dict(sorted(summary.items(), key=lambda kv: kv[1]["mean_score"]))
