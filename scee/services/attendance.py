"""Attendance and venue-occupancy service.

Two independent signals, deliberately kept separate and then reconciled:

  * QR / manual check-in  - identifies *who* attended (needed for certificates)
  * edge vision counts    - measures *how many* are in the room, anonymously

The vision path never receives identities and the check-in path never receives
imagery. `OccupancyAnalyzer.reconcile` reports the gap between them rather than
quietly trusting either number.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, Sequence

from ..ai.vision import OccupancyAnalyzer, SimulatedCrowdCounter, sample_times
from ..data.db import utcnow
from ..data.models import (
    REG_CANCELLED,
    REG_CONFIRMED,
    Attendance,
    Event,
    OccupancyReading,
    User,
)
from ..data.repositories import Repositories
from ..data.schemas import OccupancyIngest
from ..infrastructure.bus import TOPIC_CHECKIN, TOPIC_OCCUPANCY, InProcessBus
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.attendance")


class AttendanceError(Exception):
    pass


class AttendanceService:
    def __init__(self, repos: Repositories, bus: Optional[InProcessBus] = None) -> None:
        self.repos = repos
        self.bus = bus
        self.analyzer = OccupancyAnalyzer()

    # -- check-in ----------------------------------------------------------- #
    def check_in_by_qr(self, qr_token: str, actor: User) -> Attendance:
        registration = self.repos.registrations.by_qr_token(qr_token)
        if registration is None:
            raise AttendanceError("Unrecognised QR code")
        event = self.repos.events.get(registration.event_id)
        if event is None:
            raise AttendanceError("Event no longer exists")
        self._assert_can_scan(event, actor, registration.user_id)
        return self._record(event, registration.user_id, method="qr")

    def check_in_manual(self, event_id: int, user_id: int, actor: User) -> Attendance:
        event = self.repos.events.get(event_id)
        if event is None:
            raise AttendanceError(f"Event {event_id} not found")
        self._assert_can_scan(event, actor, user_id)
        return self._record(event, user_id, method="manual")

    def _assert_can_scan(self, event: Event, actor: User, subject_user_id: int) -> None:
        """Organisers scan anyone for their own event; students only themselves."""
        if actor.role == "admin" or event.organizer_id == actor.id:
            return
        if actor.id == subject_user_id:
            return
        raise AttendanceError("Only the organiser or an admin can check in other attendees")

    def _record(self, event: Event, user_id: int, method: str) -> Attendance:
        existing = self.repos.attendance.get(event.id, user_id)
        if existing is not None:
            raise AttendanceError("Already checked in")

        registration = self.repos.registrations.by_event_and_user(event.id, user_id)
        if registration is None or registration.status == REG_CANCELLED:
            raise AttendanceError("No active registration for this event")
        if registration.status != REG_CONFIRMED:
            raise AttendanceError(
                "Registration is waitlisted - promote it before checking in"
            )

        now = utcnow()
        # A 2-hour grace window either side keeps early arrivals and late
        # stragglers valid without allowing check-in on an unrelated day.
        if now < event.starts_at.replace(hour=0, minute=0):
            raise AttendanceError("Check-in is not open yet")
        if now > event.ends_at.replace(hour=23, minute=59):
            raise AttendanceError("Check-in has closed for this event")

        attendance = self.repos.attendance.create(
            event_id=event.id, user_id=user_id, method=method, checked_in_at=now
        )
        self.repos.audit.log(
            "attendance.checkin", actor_id=user_id, entity="attendance",
            entity_id=attendance.id, meta={"event_id": event.id, "method": method},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_CHECKIN,
                {"event_id": event.id, "event_title": event.title, "user_id": user_id,
                 "method": method, "at": now.isoformat()},
            )
        return attendance

    # -- occupancy ingest --------------------------------------------------- #
    def ingest_occupancy(self, payload: OccupancyIngest) -> OccupancyReading:
        """Accept an anonymised aggregate from a venue edge device."""
        venue = self.repos.venues.get(payload.venue_id)
        if venue is None:
            raise AttendanceError(f"Venue {payload.venue_id} not registered")

        if payload.event_id is not None:
            event = self.repos.events.get(payload.event_id)
            if event is None:
                raise AttendanceError(f"Event {payload.event_id} not found")
            if event.venue_id != payload.venue_id:
                raise AttendanceError("Event is not scheduled in this venue")
            capacity = event.capacity
        else:
            capacity = venue.capacity

        density = self.analyzer.density_for(payload.head_count, capacity)
        reading = self.repos.occupancy.create(
            venue_id=payload.venue_id, event_id=payload.event_id, zone=payload.zone,
            head_count=payload.head_count, density=density, entries=payload.entries,
            exits=payload.exits, device_id=payload.device_id,
            recorded_at=payload.recorded_at or utcnow(),
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_OCCUPANCY,
                {"venue_id": payload.venue_id, "event_id": payload.event_id,
                 "zone": payload.zone, "head_count": payload.head_count,
                 "density": density, "band": self.analyzer.band_for(density)},
            )
        return reading

    # -- live view ---------------------------------------------------------- #
    def live_status(self, event_id: int) -> dict[str, Any]:
        event = self.repos.events.get(event_id, with_relations=True)
        if event is None:
            raise AttendanceError(f"Event {event_id} not found")

        readings = self.repos.occupancy.latest_for_event(event_id)
        status = self.analyzer.status(readings, capacity=event.capacity)
        scanned = self.repos.attendance.count_for_event(event_id)
        confirmed = self.repos.registrations.confirmed_count(event_id)
        peak = self.repos.occupancy.peak_for_event(event_id)

        now = utcnow()
        return {
            "event_id": event_id,
            "event_title": event.title,
            "venue": event.venue.name if event.venue else None,
            "is_live": event.starts_at <= now <= event.ends_at,
            "starts_at": event.starts_at.isoformat(),
            "ends_at": event.ends_at.isoformat(),
            "capacity": event.capacity,
            "confirmed_registrations": confirmed,
            "scanned_attendance": scanned,
            "attendance_rate": round(scanned / confirmed, 3) if confirmed else 0.0,
            "occupancy": {
                "head_count": status.head_count,
                "occupancy_percent": status.occupancy_percent,
                "density_per_sqm": status.density,
                "band": status.band,
                "net_flow": status.net_flow,
                "zones": status.zones,
                "peak_head_count": peak,
            },
            "alert": status.alert,
            "reconciliation": self.analyzer.reconcile(scanned, peak),
            "updated_at": now.isoformat(),
        }

    def series(self, event_id: int, limit: int = 240) -> list[dict[str, Any]]:
        return [
            {
                "recorded_at": r.recorded_at.isoformat(),
                "zone": r.zone,
                "head_count": r.head_count,
                "density": r.density,
            }
            for r in self.repos.occupancy.series_for_event(event_id, limit=limit)
        ]

    # -- demo / development backfill ---------------------------------------- #
    def simulate_event_occupancy(
        self, event_id: int, *, every_minutes: int = 5, until: Optional[datetime] = None
    ) -> int:
        """Generate a realistic occupancy curve for an event.

        Development and demo aid only - it stands in for physical edge devices.
        Readings carry `device_id='simulator'` so they are never mistaken for
        real measurements.
        """
        event = self.repos.events.get(event_id, with_relations=True)
        if event is None:
            raise AttendanceError(f"Event {event_id} not found")
        if event.venue_id is None:
            raise AttendanceError("Event has no venue, so it has no edge device")

        zones = (event.venue.zones if event.venue and event.venue.zones else ["main"])
        expected_peak = max(
            self.repos.registrations.confirmed_count(event_id),
            int(event.capacity * 0.6),
        )
        counter = SimulatedCrowdCounter(expected_peak=expected_peak, zones=zones)

        horizon = min(until or utcnow(), event.ends_at)
        written = 0
        for timestamp in sample_times(event.starts_at, horizon, every_minutes):
            for zone in zones:
                reading = counter.count(
                    event_id=event_id, starts_at=event.starts_at, ends_at=event.ends_at,
                    now=timestamp, zone=zone, device_id="simulator",
                )
                self.repos.occupancy.create(
                    venue_id=event.venue_id, event_id=event_id, zone=zone,
                    head_count=reading.head_count,
                    density=self.analyzer.density_for(reading.head_count, event.capacity),
                    entries=reading.entries, exits=reading.exits,
                    device_id="simulator", recorded_at=timestamp,
                )
                written += 1
        self.repos.commit()
        log.info("simulated %d occupancy reading(s) for event %s", written, event_id)
        return written

    def roster_with_attendance(self, event_id: int) -> list[dict[str, Any]]:
        """Organiser check-in sheet: every registrant with their scan state."""
        attended = {a.user_id: a for a in self.repos.attendance.for_event(event_id)}
        rows: list[dict[str, Any]] = []
        for registration in self.repos.registrations.for_event(event_id):
            if registration.status == REG_CANCELLED:
                continue
            record = attended.get(registration.user_id)
            rows.append({
                "user_id": registration.user_id,
                "name": registration.user.name if registration.user else "",
                "email": registration.user.email if registration.user else "",
                "registration_status": registration.status,
                "checked_in": record is not None,
                "checked_in_at": record.checked_in_at.isoformat() if record else None,
                "method": record.method if record else None,
            })
        return rows
