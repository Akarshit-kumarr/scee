"""Post-event intelligence reports.

Assembles attendance, occupancy, sentiment, operational and benchmark sections,
then asks the LLM layer to write the narrative *from that assembled data only*.
With the local provider the narrative is composed from templates and the
computed numbers, so a report is never blocked on an API key.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Optional

from ..ai.vision import OccupancyAnalyzer
from ..data.db import utcnow
from ..data.models import EventReport
from ..data.repositories import Repositories
from ..infrastructure.logging import get_logger
from .feedback import FeedbackService
from .ml import ModelRegistry

log = get_logger("scee.services.reports")

LATE_ARRIVAL_GRACE_MINUTES = 15

NARRATIVE_SYSTEM = (
    "You write concise post-event reports for college administrators. "
    "Use only the figures supplied. Three short paragraphs: what happened, "
    "what the feedback says, what to change next time. No invented numbers."
)


class ReportService:
    def __init__(
        self,
        repos: Repositories,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        self.repos = repos
        self.registry = registry
        self.analyzer = OccupancyAnalyzer()
        self.feedback_service = FeedbackService(repos)

    # -- assembly ----------------------------------------------------------- #
    def build(self, event_id: int, persist: bool = True) -> dict[str, Any]:
        event = self.repos.events.get(event_id, with_relations=True)
        if event is None:
            raise ValueError(f"Event {event_id} not found")

        confirmed = self.repos.registrations.confirmed_count(event_id)
        waitlisted = self.repos.registrations.waitlist_count(event_id)
        attended = self.repos.attendance.count_for_event(event_id)
        attendance_rate = round(attended / confirmed, 3) if confirmed else 0.0

        series = list(self.repos.occupancy.series_for_event(event_id))
        peak = self.analyzer.peak_window(series)
        dwell = self.analyzer.dwell_estimate(series, attended)

        feedback = self.feedback_service.event_analysis(event_id)
        benchmarks = self._benchmarks(event, attendance_rate)
        operations = self._operations(event, attended, series)
        recommendations = self._recommendations(
            event, attendance_rate, feedback, operations, benchmarks
        )

        payload: dict[str, Any] = {
            "event": {
                "id": event.id,
                "title": event.title,
                "category": event.category,
                "department": event.department,
                "speaker": event.speaker,
                "venue": event.venue.name if event.venue else None,
                "starts_at": event.starts_at.isoformat(),
                "ends_at": event.ends_at.isoformat(),
                "duration_hours": round(
                    (event.ends_at - event.starts_at).total_seconds() / 3600, 1
                ),
                "capacity": event.capacity,
                "status": event.status,
                "organizer": event.organizer.name if event.organizer else None,
            },
            "attendance": {
                "confirmed_registrations": confirmed,
                "waitlisted": waitlisted,
                "checked_in": attended,
                "attendance_rate": attendance_rate,
                "no_show_count": max(0, confirmed - attended),
                "no_show_rate": round(1 - attendance_rate, 3) if confirmed else 0.0,
                "fill_rate": round(100.0 * confirmed / max(event.capacity, 1), 1),
                "check_in_methods": self._check_in_methods(event_id),
            },
            "occupancy": {
                "readings": len(series),
                "peak": {
                    "head_count": peak["head_count"] if peak else 0,
                    "zone": peak["zone"] if peak else None,
                    "at": peak["at"].isoformat() if peak and peak["at"] else None,
                } if peak else None,
                "average_dwell_minutes": dwell,
                "reconciliation": self.analyzer.reconcile(
                    attended, peak["head_count"] if peak else 0
                ),
            },
            "feedback": feedback,
            "operations": operations,
            "benchmarks": benchmarks,
            "recommendations": recommendations,
            "revenue": round(event.price * confirmed, 2) if event.is_paid else 0.0,
            "certificates_issued": len(
                [c for c in self.repos.attendance.for_event(event_id)
                 if self.repos.certificates.get(event_id, c.user_id) is not None]
            ),
            "generated_at": utcnow().isoformat(),
        }

        narrative, generated_by = self._narrative(payload)
        payload["narrative"] = narrative

        if persist:
            self.repos.reports.create(
                event_id=event_id, payload=payload, narrative=narrative,
                generated_by=generated_by,
            )
            self.repos.commit()
        log.info("report built for event %s (%s)", event_id, generated_by)

        return {
            "event_id": event_id,
            "generated_at": payload["generated_at"],
            "generated_by": generated_by,
            "narrative": narrative,
            "payload": payload,
        }

    def latest(self, event_id: int) -> Optional[dict[str, Any]]:
        report: Optional[EventReport] = self.repos.reports.latest_for_event(event_id)
        if report is None:
            return None
        return {
            "event_id": event_id,
            "generated_at": report.generated_at.isoformat(),
            "generated_by": report.generated_by,
            "narrative": report.narrative,
            "payload": report.payload,
        }

    # -- sections ----------------------------------------------------------- #
    def _check_in_methods(self, event_id: int) -> dict[str, int]:
        methods: dict[str, int] = {}
        for record in self.repos.attendance.for_event(event_id):
            methods[record.method] = methods.get(record.method, 0) + 1
        return methods

    def _benchmarks(self, event, attendance_rate: float) -> dict[str, Any]:
        """Compare against this campus's own history for the same category."""
        history = [
            row for row in self.repos.attendance.history()
            if row["category"] == event.category and row["event_id"] != event.id
            and row["registered"] > 0
        ]
        if not history:
            return {
                "category": event.category, "sample_size": 0,
                "note": "Not enough comparable events yet for a benchmark.",
            }
        rates = [row["attended"] / row["registered"] for row in history]
        category_mean = sum(rates) / len(rates)
        delta = attendance_rate - category_mean
        return {
            "category": event.category,
            "sample_size": len(history),
            "category_mean_attendance_rate": round(category_mean, 3),
            "this_event_attendance_rate": attendance_rate,
            "delta": round(delta, 3),
            "percentile": round(
                100.0 * sum(1 for r in rates if r <= attendance_rate) / len(rates), 1
            ),
            "verdict": (
                "above the category average" if delta > 0.05 else
                "below the category average" if delta < -0.05 else
                "in line with the category average"
            ),
        }

    def _operations(self, event, attended: int, series: list) -> dict[str, Any]:
        """Check-in throughput and crowding incidents."""
        records = sorted(
            self.repos.attendance.for_event(event.id), key=lambda a: a.checked_in_at
        )
        throughput = None
        if len(records) >= 2:
            minutes = (records[-1].checked_in_at - records[0].checked_in_at).total_seconds() / 60
            throughput = round(len(records) / minutes, 2) if minutes > 0 else None

        crowded = [r for r in series if r.density >= 3.0]

        # A 15-minute grace window: arriving a few minutes after the scheduled
        # start is normal, not a late arrival worth flagging to an organiser.
        late_cutoff = event.starts_at + timedelta(minutes=LATE_ARRIVAL_GRACE_MINUTES)
        late_arrivals = sum(1 for r in records if r.checked_in_at > late_cutoff)
        return {
            "check_in_throughput_per_minute": throughput,
            "first_check_in": records[0].checked_in_at.isoformat() if records else None,
            "last_check_in": records[-1].checked_in_at.isoformat() if records else None,
            "late_arrivals": late_arrivals,
            "late_arrival_share": round(late_arrivals / attended, 2) if attended else 0.0,
            "crowding_incidents": len(crowded),
            "max_density": max((r.density for r in series), default=0.0),
        }

    def _recommendations(
        self, event, attendance_rate: float, feedback: dict, operations: dict, benchmarks: dict
    ) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []

        if attendance_rate and attendance_rate < 0.6:
            items.append({
                "priority": "high", "area": "attendance",
                "action": f"Attendance was {round(attendance_rate * 100)}% of confirmed "
                          "registrations. Add 24-hour reminders and a waitlist release "
                          "window to recover no-shows.",
            })
        for weak in feedback.get("improvements", []):
            items.append({
                "priority": "high" if weak["score"] < -0.4 else "medium",
                "area": weak["aspect"],
                "action": f"Feedback on {weak['aspect'].replace('_', ' ')} was negative "
                          f"({weak['score']}) across {weak['mentions']} mentions. "
                          "Address this before the next edition.",
            })
        if operations.get("crowding_incidents"):
            items.append({
                "priority": "high", "area": "safety",
                "action": f"{operations['crowding_incidents']} reading(s) exceeded "
                          "3 people/sqm. Book a larger venue or cap admissions.",
            })
        throughput = operations.get("check_in_throughput_per_minute")
        if throughput is not None and throughput < 2:
            items.append({
                "priority": "medium", "area": "check-in",
                "action": f"Check-in ran at {throughput}/minute. Add a second scanning "
                          "desk to cut the entry queue.",
            })
        if feedback.get("response_rate", 0) < 0.3 and feedback.get("responses", 0) >= 0:
            items.append({
                "priority": "medium", "area": "feedback",
                "action": "Feedback response rate was under 30%. Prompt attendees at "
                          "check-out while they are still on site.",
            })
        if benchmarks.get("delta") is not None and benchmarks["delta"] > 0.1:
            items.append({
                "priority": "low", "area": "replication",
                "action": f"This event beat the {event.category} average by "
                          f"{round(benchmarks['delta'] * 100)} points. Document the "
                          "format and reuse it.",
            })
        for strength in feedback.get("strengths", [])[:1]:
            items.append({
                "priority": "low", "area": strength["aspect"],
                "action": f"{strength['aspect'].replace('_', ' ').title()} scored well "
                          f"({strength['score']}). Keep this element unchanged.",
            })

        if not items:
            items.append({
                "priority": "low", "area": "general",
                "action": "No material issues detected. Repeat the current format.",
            })
        order = {"high": 0, "medium": 1, "low": 2}
        return sorted(items, key=lambda i: order[i["priority"]])[:6]

    # -- narrative ---------------------------------------------------------- #
    def _narrative(self, payload: dict[str, Any]) -> tuple[str, str]:
        facts = self._facts_block(payload)

        if self.registry is not None:
            provider = self.registry.evara.provider
            provider_name = getattr(provider, "name", "local")
            if provider_name != "local":
                try:
                    completion = provider.complete(NARRATIVE_SYSTEM, "Write the report.", facts)
                    # A "local" completion means the remote call failed and the
                    # extractive fallback answered; the template reads better.
                    if completion.provider != "local" and completion.text.strip():
                        return completion.text.strip(), completion.provider
                except Exception:
                    log.warning("narrative generation failed; using template", exc_info=True)

        return self._template_narrative(payload), "template"

    @staticmethod
    def _facts_block(payload: dict[str, Any]) -> str:
        event, attendance = payload["event"], payload["attendance"]
        feedback, benchmarks = payload["feedback"], payload["benchmarks"]
        lines = [
            f"Event: {event['title']} ({event['category']}, {event['department']})",
            f"Date: {event['starts_at']}, venue {event['venue']}, capacity {event['capacity']}",
            f"Confirmed registrations: {attendance['confirmed_registrations']}, "
            f"checked in: {attendance['checked_in']}, "
            f"attendance rate: {attendance['attendance_rate']}, "
            f"no-shows: {attendance['no_show_count']}",
            f"Peak occupancy: {(payload['occupancy'].get('peak') or {}).get('head_count', 0)}",
            f"Feedback responses: {feedback.get('responses', 0)}, "
            f"average rating: {feedback.get('average_rating')}, "
            f"sentiment: {feedback.get('sentiment_split')}",
            f"Strengths: {[s['aspect'] for s in feedback.get('strengths', [])]}",
            f"Improvements: {[w['aspect'] for w in feedback.get('improvements', [])]}",
            f"Benchmark verdict: {benchmarks.get('verdict', 'n/a')}",
            "Recommendations: "
            + "; ".join(item["action"] for item in payload["recommendations"]),
        ]
        return "\n".join(lines)

    @staticmethod
    def _template_narrative(payload: dict[str, Any]) -> str:
        event, attendance = payload["event"], payload["attendance"]
        feedback, benchmarks = payload["feedback"], payload["benchmarks"]
        occupancy = payload["occupancy"]

        paragraphs: list[str] = []

        peak = (occupancy.get("peak") or {}).get("head_count", 0)
        first = (
            f"{event['title']} ran on {event['starts_at'][:10]} "
            f"at {event['venue'] or 'an unassigned venue'} with a capacity of "
            f"{event['capacity']}. {attendance['confirmed_registrations']} students "
            f"held confirmed seats and {attendance['checked_in']} checked in, an "
            f"attendance rate of {round(attendance['attendance_rate'] * 100)}% "
            f"({attendance['no_show_count']} no-shows)."
        )
        if peak:
            first += (
                f" Venue sensors recorded a peak of {peak} people in the room"
                + (f", averaging {occupancy['average_dwell_minutes']} minutes per attendee."
                   if occupancy.get("average_dwell_minutes") else ".")
            )
        if benchmarks.get("verdict") and benchmarks.get("sample_size"):
            first += (
                f" Against {benchmarks['sample_size']} comparable {event['category']} "
                f"events, this was {benchmarks['verdict']}."
            )
        paragraphs.append(first)

        if feedback.get("responses"):
            split = feedback["sentiment_split"]
            second = (
                f"{feedback['responses']} attendees left feedback "
                f"({round(feedback.get('response_rate', 0) * 100)}% of those who attended), "
                f"averaging {feedback['average_rating']} out of 5. "
                f"Sentiment was {split['positive']} positive, {split['neutral']} neutral "
                f"and {split['negative']} negative."
            )
            if feedback.get("strengths"):
                second += (
                    " Strongest aspects: "
                    + ", ".join(s["aspect"].replace("_", " ") for s in feedback["strengths"])
                    + "."
                )
            if feedback.get("improvements"):
                second += (
                    " Weakest aspects: "
                    + ", ".join(w["aspect"].replace("_", " ") for w in feedback["improvements"])
                    + "."
                )
        else:
            second = (
                "No feedback was submitted, so there is no sentiment signal for this "
                "event. Collecting feedback at check-out would make the next report "
                "far more useful."
            )
        paragraphs.append(second)

        actions = payload["recommendations"]
        third = "For the next edition: " + " ".join(
            f"({i}) {item['action']}" for i, item in enumerate(actions[:3], start=1)
        )
        paragraphs.append(third)

        return "\n\n".join(paragraphs)

    # -- bulk --------------------------------------------------------------- #
    def build_for_completed_events(self, limit: int = 50) -> int:
        built = 0
        for event in self.repos.events.past(limit=limit):
            if self.repos.reports.latest_for_event(event.id) is None:
                try:
                    self.build(event.id)
                    built += 1
                except Exception:
                    log.exception("report generation failed for event %s", event.id)
        return built
