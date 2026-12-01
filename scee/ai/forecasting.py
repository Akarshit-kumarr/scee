"""Predictive analytics: attendance, no-shows, resources, conflicts and budget.

Models are intentionally simple and explainable - ridge-regularised linear
regression and category base rates fitted on this campus's own completed
events, implemented with numpy. That matters more than raw accuracy here:
an organiser needs to see *why* a forecast says 180 and not 240.

All predictors degrade gracefully. With no history at all they fall back to
documented prior rates and report low confidence rather than guessing
confidently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence

import numpy as np

# Prior show-up rate used before this campus has its own history.
PRIOR_SHOW_RATE = 0.68
PRIOR_PAID_SHOW_RATE = 0.82  # paid tickets have materially lower no-show


@dataclass
class AttendanceForecast:
    event_id: int
    predicted_attendance: int
    predicted_no_show_rate: float
    confidence: float
    capacity_utilisation: float
    recommended_waitlist: int
    method: str
    drivers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "predicted_attendance": self.predicted_attendance,
            "predicted_no_show_rate": self.predicted_no_show_rate,
            "confidence": self.confidence,
            "capacity_utilisation": self.capacity_utilisation,
            "recommended_waitlist": self.recommended_waitlist,
            "method": self.method,
            "drivers": self.drivers,
        }


class AttendanceForecaster:
    """Predicts turnout from registrations plus event features.

    Feature vector: [registrations, capacity, is_paid, is_weekend, hour_of_day,
    lead_time_days]. Target: attended count. Fitted with ridge regression; the
    category base rate is used when there are too few samples to fit.
    """

    MIN_SAMPLES_FOR_REGRESSION = 8

    def __init__(self, ridge_lambda: float = 1.0) -> None:
        self.ridge_lambda = ridge_lambda
        self._coefficients: Optional[np.ndarray] = None
        self._category_rates: dict[str, float] = {}
        self._global_rate: float = PRIOR_SHOW_RATE
        self._sample_size = 0
        self._r_squared: Optional[float] = None
        self.fitted_at: Optional[datetime] = None

    # -- training ----------------------------------------------------------- #
    def fit(self, history: Sequence[dict[str, Any]], now: Optional[datetime] = None) -> "AttendanceForecaster":
        usable = [h for h in history if h.get("registered", 0) > 0]
        self._sample_size = len(usable)
        self.fitted_at = now or datetime.utcnow()

        if not usable:
            self._coefficients, self._category_rates = None, {}
            self._global_rate = PRIOR_SHOW_RATE
            return self

        # Category-level show-up rates - always computed, used as fallback.
        by_category: dict[str, list[float]] = {}
        all_rates: list[float] = []
        for row in usable:
            rate = min(1.0, row["attended"] / max(row["registered"], 1))
            by_category.setdefault(str(row.get("category", "other")), []).append(rate)
            all_rates.append(rate)
        self._category_rates = {
            category: round(float(np.mean(rates)), 4) for category, rates in by_category.items()
        }
        self._global_rate = round(float(np.mean(all_rates)), 4)

        if self._sample_size >= self.MIN_SAMPLES_FOR_REGRESSION:
            features = np.array([self._features(row) for row in usable], dtype=np.float64)
            targets = np.array([float(row["attended"]) for row in usable], dtype=np.float64)
            self._coefficients = self._ridge(features, targets)
            self._r_squared = self._score(features, targets, self._coefficients)
        else:
            self._coefficients, self._r_squared = None, None
        return self

    def _ridge(self, features: np.ndarray, targets: np.ndarray) -> np.ndarray:
        design = np.hstack([features, np.ones((features.shape[0], 1))])
        n_params = design.shape[1]
        penalty = self.ridge_lambda * np.eye(n_params)
        penalty[-1, -1] = 0.0  # never penalise the intercept
        gram = design.T @ design + penalty
        return np.linalg.solve(gram, design.T @ targets)

    @staticmethod
    def _score(features: np.ndarray, targets: np.ndarray, coefficients: np.ndarray) -> float:
        design = np.hstack([features, np.ones((features.shape[0], 1))])
        predictions = design @ coefficients
        ss_res = float(np.sum((targets - predictions) ** 2))
        ss_tot = float(np.sum((targets - targets.mean()) ** 2))
        return round(1.0 - ss_res / ss_tot, 3) if ss_tot > 0 else 0.0

    @staticmethod
    def _features(row: dict[str, Any]) -> list[float]:
        starts_at: datetime = row.get("starts_at") or datetime.utcnow()
        created_at: Optional[datetime] = row.get("created_at")
        lead_days = (starts_at - created_at).days if created_at else 14
        return [
            float(row.get("registered", 0)),
            float(row.get("capacity", 0)),
            1.0 if row.get("is_paid") else 0.0,
            1.0 if starts_at.weekday() >= 5 else 0.0,
            float(starts_at.hour),
            float(max(0, min(lead_days, 120))),
        ]

    # -- prediction --------------------------------------------------------- #
    def predict(
        self,
        *,
        event_id: int,
        registered: int,
        capacity: int,
        category: str = "other",
        is_paid: bool = False,
        starts_at: Optional[datetime] = None,
        created_at: Optional[datetime] = None,
        waitlisted: int = 0,
    ) -> AttendanceForecast:
        starts_at = starts_at or datetime.utcnow()
        drivers: list[str] = []

        base_rate = self._category_rates.get(category, self._global_rate)
        if is_paid:
            # Paid attendance holds up better; blend toward the paid prior.
            base_rate = min(1.0, (base_rate + PRIOR_PAID_SHOW_RATE) / 2)
            drivers.append("Paid entry raises the expected show-up rate")

        if self._coefficients is not None:
            row = {
                "registered": registered, "capacity": capacity, "is_paid": is_paid,
                "starts_at": starts_at, "created_at": created_at,
            }
            design = np.array(self._features(row) + [1.0], dtype=np.float64)
            prediction = float(design @ self._coefficients)
            method = f"ridge-regression(n={self._sample_size})"
            drivers.append(
                f"Fitted on {self._sample_size} past events"
                + (f", R2={self._r_squared}" if self._r_squared is not None else "")
            )
            # Keep the regression honest against the simple rate model.
            rate_prediction = registered * base_rate
            prediction = 0.65 * prediction + 0.35 * rate_prediction
            confidence = min(0.9, 0.45 + 0.05 * min(self._sample_size, 8))
        else:
            prediction = registered * base_rate
            method = (f"category-base-rate({category})" if category in self._category_rates
                      else "prior-base-rate")
            drivers.append(
                f"Base show-up rate {round(base_rate * 100)}% "
                + (f"for {category} events" if category in self._category_rates
                   else "(campus history not yet available)")
            )
            confidence = 0.55 if self._sample_size else 0.3

        # Weekend and evening slots reliably draw better on campus.
        if starts_at.weekday() >= 5:
            prediction *= 1.04
            drivers.append("Weekend slot historically draws slightly better")
        if 17 <= starts_at.hour <= 20:
            prediction *= 1.03
            drivers.append("Evening slot avoids class conflicts")
        if 8 <= starts_at.hour <= 9:
            prediction *= 0.94
            drivers.append("Early-morning slot reduces turnout")

        predicted = int(max(0, min(round(prediction), capacity)))
        no_show_rate = round(1.0 - (predicted / registered), 3) if registered else 0.0
        utilisation = round(100.0 * predicted / max(capacity, 1), 1)

        # Waitlist enough to cover expected no-shows without overfilling.
        expected_gap = max(0, registered - predicted)
        recommended_waitlist = int(min(max(expected_gap, round(capacity * 0.08)), capacity * 0.3))
        if waitlisted >= recommended_waitlist and recommended_waitlist:
            drivers.append(f"Current waitlist of {waitlisted} already covers expected no-shows")

        if utilisation < 55:
            drivers.append("Low projected utilisation - consider extra promotion")

        return AttendanceForecast(
            event_id=event_id,
            predicted_attendance=predicted,
            predicted_no_show_rate=max(0.0, no_show_rate),
            confidence=round(confidence, 2),
            capacity_utilisation=utilisation,
            recommended_waitlist=recommended_waitlist,
            method=method,
            drivers=drivers[:4],
        )

    @property
    def stats(self) -> dict:
        return {
            "sample_size": self._sample_size,
            "has_regression": self._coefficients is not None,
            "r_squared": self._r_squared,
            "global_show_rate": self._global_rate,
            "category_rates": self._category_rates,
            "fitted_at": self.fitted_at.isoformat() if self.fitted_at else None,
        }


# --------------------------------------------------------------------------- #
# Resource, budget and calendar models
# --------------------------------------------------------------------------- #
@dataclass
class ResourcePlan:
    expected_attendance: int
    seating: int
    catering_units: int
    volunteers: int
    av_kits: int
    washroom_units: int
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "expected_attendance": self.expected_attendance,
            "seating": self.seating,
            "catering_units": self.catering_units,
            "volunteers": self.volunteers,
            "av_kits": self.av_kits,
            "washroom_units": self.washroom_units,
            "notes": self.notes,
        }


def plan_resources(
    expected_attendance: int,
    *,
    duration_hours: float = 2.0,
    provides_catering: bool = True,
    venue_capacity: Optional[int] = None,
) -> ResourcePlan:
    """Staffing and supply sizing from the attendance forecast.

    Ratios are planning heuristics, documented here so an organiser can
    override them for their own campus norms:
      seating      +8% buffer over expected attendance
      catering     +10% over expected, only for sessions beyond 90 minutes
      volunteers   1 per 40 attendees, minimum 2
      AV kits      1 per 150 attendees, minimum 1
      washrooms    1 unit per 60 attendees
    """
    expected = max(0, expected_attendance)
    notes: list[str] = []

    seating = int(round(expected * 1.08))
    if venue_capacity is not None and seating > venue_capacity:
        notes.append(f"Seating need ({seating}) exceeds venue capacity ({venue_capacity}).")
        seating = venue_capacity

    catering = 0
    if provides_catering and duration_hours >= 1.5:
        catering = int(round(expected * 1.10))
    elif provides_catering:
        notes.append("Session under 90 minutes - catering usually not required.")

    volunteers = max(2, int(round(expected / 40)))
    av_kits = max(1, int(round(expected / 150)))
    washrooms = max(1, int(round(expected / 60)))

    if duration_hours >= 4:
        volunteers += 1
        notes.append("Long session - added one volunteer for shift relief.")

    return ResourcePlan(
        expected_attendance=expected, seating=seating, catering_units=catering,
        volunteers=volunteers, av_kits=av_kits, washroom_units=washrooms, notes=notes,
    )


def forecast_budget(
    expected_attendance: int,
    *,
    ticket_price: float = 0.0,
    per_head_cost: float = 120.0,
    fixed_cost: float = 8000.0,
) -> dict:
    """Revenue, cost and break-even projection for a paid or sponsored event."""
    revenue = round(expected_attendance * max(0.0, ticket_price), 2)
    variable_cost = round(expected_attendance * max(0.0, per_head_cost), 2)
    total_cost = round(variable_cost + max(0.0, fixed_cost), 2)
    margin = ticket_price - per_head_cost
    break_even = int(np.ceil(fixed_cost / margin)) if margin > 0 else None
    return {
        "expected_attendance": expected_attendance,
        "projected_revenue": revenue,
        "projected_cost": total_cost,
        "projected_net": round(revenue - total_cost, 2),
        "break_even_attendance": break_even,
        "cost_per_attendee": round(total_cost / max(expected_attendance, 1), 2),
        "note": (
            "Ticket price does not cover per-head cost; the event needs sponsorship "
            "or an institutional subsidy." if margin <= 0 and ticket_price > 0 else
            "Free event - cost is fully institutional." if ticket_price == 0 else
            f"Breaks even at {break_even} attendees."
        ),
    }


def detect_conflicts(
    candidate_start: datetime,
    candidate_end: datetime,
    *,
    overlapping_events: Sequence[Any] = (),
    exam_windows: Sequence[tuple[datetime, datetime]] = (),
    holidays: Sequence[datetime] = (),
) -> dict:
    """Calendar intelligence: venue clashes, exam periods, holidays, odd slots."""
    issues: list[dict[str, str]] = []

    for event in overlapping_events:
        issues.append({
            "severity": "high",
            "type": "overlap",
            "message": (
                f"Overlaps '{getattr(event, 'title', 'another event')}' "
                f"({getattr(event, 'starts_at', '')} - {getattr(event, 'ends_at', '')})"
            ),
        })

    for window_start, window_end in exam_windows:
        if candidate_start < window_end and candidate_end > window_start:
            issues.append({
                "severity": "high",
                "type": "exam_period",
                "message": f"Falls inside an examination window "
                           f"({window_start:%d %b} - {window_end:%d %b}).",
            })

    for holiday in holidays:
        if holiday.date() == candidate_start.date():
            issues.append({
                "severity": "medium",
                "type": "holiday",
                "message": f"Scheduled on a declared holiday ({holiday:%d %b %Y}).",
            })

    if candidate_start.weekday() < 5 and 9 <= candidate_start.hour < 16:
        issues.append({
            "severity": "medium",
            "type": "class_hours",
            "message": "Falls within weekday class hours (09:00-16:00); expect lower turnout.",
        })

    if candidate_start.hour >= 21 or candidate_start.hour < 7:
        issues.append({
            "severity": "medium",
            "type": "odd_hours",
            "message": "Scheduled outside normal campus hours.",
        })

    if (candidate_end - candidate_start).total_seconds() > 10 * 3600:
        issues.append({
            "severity": "low",
            "type": "duration",
            "message": "Session longer than 10 hours - consider splitting into days.",
        })

    severity_rank = {"high": 3, "medium": 2, "low": 1}
    worst = max((severity_rank[i["severity"]] for i in issues), default=0)
    return {
        "has_conflicts": bool(issues),
        "severity": {3: "high", 2: "medium", 1: "low", 0: "none"}[worst],
        "issues": issues,
        "recommendation": (
            "Reschedule - a high-severity clash will cut attendance." if worst == 3 else
            "Workable, but review the flagged items." if worst == 2 else
            "Slot looks clear."
        ),
    }


def engagement_score(
    *,
    attendance_rate: float,
    average_rating: Optional[float],
    feedback_response_rate: float,
    sentiment_score: float,
    dwell_ratio: Optional[float] = None,
) -> float:
    """Composite 0-100 engagement index used on the dashboard.

    Weights: attendance 40, rating 25, sentiment 20, feedback response 15.
    Dwell ratio, when vision data exists, adjusts the result by up to +/-5.
    """
    rating_component = ((average_rating - 1) / 4) if average_rating else 0.5
    sentiment_component = (sentiment_score + 1) / 2

    score = (
        40 * max(0.0, min(1.0, attendance_rate))
        + 25 * max(0.0, min(1.0, rating_component))
        + 20 * max(0.0, min(1.0, sentiment_component))
        + 15 * max(0.0, min(1.0, feedback_response_rate))
    )
    if dwell_ratio is not None:
        score += 5 * (max(0.0, min(1.5, dwell_ratio)) - 0.75) / 0.75
    return round(max(0.0, min(100.0, score)), 1)


def trend(series: Sequence[float]) -> dict:
    """Least-squares slope over a short series - used for sparkline captions."""
    if len(series) < 2:
        return {"slope": 0.0, "direction": "flat", "change_percent": 0.0}
    y = np.array(series, dtype=np.float64)
    x = np.arange(len(y), dtype=np.float64)
    slope = float(np.polyfit(x, y, 1)[0])
    first, last = y[0], y[-1]
    change = round(100.0 * (last - first) / first, 1) if first else 0.0
    return {
        "slope": round(slope, 3),
        "direction": "up" if slope > 0.05 else "down" if slope < -0.05 else "flat",
        "change_percent": change,
    }
