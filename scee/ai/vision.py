"""Crowd and attendance analysis from venue edge devices.

Privacy model from the synopsis, implemented literally: video never leaves the
venue. An edge device runs the detector locally and posts only aggregate
counts - head count, zone density, entries and exits - signed with an HMAC
shared secret. This module holds:

  * `YoloCrowdCounter`  - the real detector, active when `ultralytics` is
    installed and a camera/clip is available. Returns counts, never frames.
  * `SimulatedCrowdCounter` - a deterministic arrival-curve generator used for
    development and demos, so the whole pipeline is testable with no camera.
  * `OccupancyAnalyzer` - server-side interpretation of the counts: density
    bands, crowding alerts, entry/exit flow and vision-vs-scan reconciliation.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, Protocol, Sequence

# Density bands in people per square metre (ISO-style crowd safety thresholds).
DENSITY_COMFORTABLE = 1.0
DENSITY_BUSY = 2.0
DENSITY_CROWDED = 3.0
DENSITY_CRITICAL = 4.0

# Assumed usable floor area per seat when a venue does not declare its area.
DEFAULT_AREA_PER_SEAT_SQM = 1.2


@dataclass
class CrowdReading:
    """What an edge device is allowed to emit."""

    head_count: int
    entries: int = 0
    exits: int = 0
    zone: str = "main"
    device_id: str = "edge-01"
    captured_at: Optional[datetime] = None
    detector: str = "simulated"

    def as_payload(self, venue_id: int, event_id: Optional[int] = None) -> dict:
        return {
            "venue_id": venue_id,
            "event_id": event_id,
            "zone": self.zone,
            "head_count": self.head_count,
            "entries": self.entries,
            "exits": self.exits,
            "device_id": self.device_id,
        }


class CrowdCounter(Protocol):
    name: str

    def count(self, *args, **kwargs) -> CrowdReading: ...


class YoloCrowdCounter:  # pragma: no cover - needs ultralytics + a camera
    """YOLO person detection, executed on the edge device.

    The frame is read, counted and discarded in-process. Only the integer
    count leaves this method, which is what makes the privacy claim real
    rather than a policy promise.
    """

    name = "yolo"

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.35) -> None:
        from ultralytics import YOLO  # type: ignore

        self._model = YOLO(model_path)
        self.confidence = confidence
        self._previous_count: Optional[int] = None

    def count(self, frame, zone: str = "main", device_id: str = "edge-01") -> CrowdReading:
        results = self._model.predict(frame, verbose=False, conf=self.confidence)
        people = 0
        for result in results:
            names = getattr(result, "names", {})
            for box in getattr(result, "boxes", []):
                class_id = int(box.cls[0])
                if str(names.get(class_id, "")).lower() == "person":
                    people += 1

        entries = exits = 0
        if self._previous_count is not None:
            delta = people - self._previous_count
            entries, exits = max(0, delta), max(0, -delta)
        self._previous_count = people

        # `frame` goes out of scope here; nothing is stored or transmitted.
        return CrowdReading(
            head_count=people, entries=entries, exits=exits, zone=zone,
            device_id=device_id, captured_at=datetime.utcnow(), detector=self.name,
        )


class SimulatedCrowdCounter:
    """Deterministic crowd curve for development, demos and tests.

    Models a realistic arrival pattern: a ramp before the start time, a plateau
    through the session, and a decay near the end. Deterministic per
    (event, zone, minute) so repeated runs and tests are reproducible.
    """

    name = "simulated"

    def __init__(self, expected_peak: int, zones: Sequence[str] = ("main",)) -> None:
        self.expected_peak = max(1, expected_peak)
        self.zones = list(zones) or ["main"]
        self._last: dict[str, int] = {}

    def count(
        self,
        *,
        event_id: int,
        starts_at: datetime,
        ends_at: datetime,
        now: datetime,
        zone: str = "main",
        device_id: str = "edge-01",
    ) -> CrowdReading:
        occupancy = self._curve(event_id, starts_at, ends_at, now, zone)
        previous = self._last.get(zone, 0)
        delta = occupancy - previous
        self._last[zone] = occupancy
        return CrowdReading(
            head_count=occupancy,
            entries=max(0, delta),
            exits=max(0, -delta),
            zone=zone,
            device_id=device_id,
            captured_at=now,
            detector=self.name,
        )

    def _curve(
        self, event_id: int, starts_at: datetime, ends_at: datetime, now: datetime, zone: str
    ) -> int:
        duration = max((ends_at - starts_at).total_seconds(), 1.0)
        elapsed = (now - starts_at).total_seconds()
        zone_share = 1.0 / len(self.zones)
        peak = self.expected_peak * zone_share

        if elapsed < -1800:
            shape = 0.0
        elif elapsed < 0:
            shape = 0.35 * (1 + elapsed / 1800)          # pre-event arrivals
        elif elapsed <= duration * 0.25:
            shape = 0.35 + 0.65 * (elapsed / (duration * 0.25))
        elif elapsed <= duration * 0.8:
            shape = 1.0
        elif elapsed <= duration:
            shape = 1.0 - 0.7 * ((elapsed - duration * 0.8) / (duration * 0.2))
        else:
            shape = max(0.0, 0.3 - (elapsed - duration) / 3600)

        # Deterministic jitter keyed on event/zone/minute (no RNG state).
        seed = f"{event_id}:{zone}:{int(now.timestamp() // 60)}"
        jitter_bits = int(hashlib.sha256(seed.encode()).hexdigest()[:4], 16) / 0xFFFF
        jitter = 0.92 + 0.16 * jitter_bits

        return max(0, int(round(peak * shape * jitter)))


@dataclass
class OccupancyStatus:
    head_count: int
    capacity: int
    occupancy_percent: float
    density: float
    band: str
    alert: Optional[str] = None
    net_flow: int = 0
    zones: dict[str, int] = field(default_factory=dict)


class OccupancyAnalyzer:
    """Turns raw counts into the signals the dashboard and alerts need."""

    def __init__(self, area_per_seat_sqm: float = DEFAULT_AREA_PER_SEAT_SQM) -> None:
        self.area_per_seat = max(0.3, area_per_seat_sqm)

    def density_for(self, head_count: int, capacity: int) -> float:
        """People per square metre, from capacity-derived floor area."""
        area = max(capacity, 1) * self.area_per_seat
        return round(head_count / area, 3)

    @staticmethod
    def band_for(density: float) -> str:
        if density < DENSITY_COMFORTABLE:
            return "comfortable"
        if density < DENSITY_BUSY:
            return "busy"
        if density < DENSITY_CROWDED:
            return "crowded"
        if density < DENSITY_CRITICAL:
            return "very crowded"
        return "critical"

    def status(
        self,
        readings: Sequence,
        capacity: int,
        *,
        head_count_attr: str = "head_count",
    ) -> OccupancyStatus:
        """Aggregate the latest reading per zone into one venue status."""
        if not readings:
            return OccupancyStatus(
                head_count=0, capacity=capacity, occupancy_percent=0.0, density=0.0,
                band="empty",
            )

        zones = {
            str(getattr(r, "zone", "main")): int(getattr(r, head_count_attr, 0))
            for r in readings
        }
        total = sum(zones.values())
        entries = sum(int(getattr(r, "entries", 0)) for r in readings)
        exits = sum(int(getattr(r, "exits", 0)) for r in readings)

        density = self.density_for(total, capacity)
        band = self.band_for(density)
        occupancy_percent = round(100.0 * total / max(capacity, 1), 1)

        alert = None
        if occupancy_percent >= 100:
            alert = f"Venue at or above capacity ({total}/{capacity}). Stop admissions."
        elif band in {"very crowded", "critical"}:
            alert = f"Crowd density {density}/sqm in the busiest zone. Open overflow seating."
        elif occupancy_percent >= 90:
            alert = f"Venue {occupancy_percent}% full. Prepare overflow."

        return OccupancyStatus(
            head_count=total, capacity=capacity, occupancy_percent=occupancy_percent,
            density=density, band=band, alert=alert, net_flow=entries - exits, zones=zones,
        )

    @staticmethod
    def reconcile(scanned_attendance: int, vision_peak: int) -> dict:
        """Compare QR check-ins against the vision peak.

        A large gap means either unscanned walk-ins or a mis-calibrated camera -
        both are worth flagging rather than silently trusting one number.
        """
        if vision_peak <= 0:
            return {
                "scanned": scanned_attendance, "vision_peak": 0, "gap": 0,
                "gap_percent": 0.0, "note": "No vision data for this event.",
            }
        gap = vision_peak - scanned_attendance
        gap_percent = round(100.0 * gap / max(vision_peak, 1), 1)
        if abs(gap_percent) <= 10:
            note = "Scan and vision counts agree within 10%."
        elif gap > 0:
            note = (f"{gap} more people seen than scanned ({gap_percent}%). "
                    "Likely unscanned walk-ins.")
        else:
            note = (f"{abs(gap)} more scans than people seen ({gap_percent}%). "
                    "Check for early departures or camera coverage gaps.")
        return {
            "scanned": scanned_attendance, "vision_peak": vision_peak, "gap": gap,
            "gap_percent": gap_percent, "note": note,
        }

    @staticmethod
    def peak_window(series: Sequence) -> Optional[dict]:
        """When the venue was busiest, summing all zones at each timestamp."""
        if not series:
            return None

        totals: dict = {}
        busiest_zone: dict = {}
        for reading in series:
            stamp = getattr(reading, "recorded_at", None)
            count = int(getattr(reading, "head_count", 0))
            totals[stamp] = totals.get(stamp, 0) + count
            if count > busiest_zone.get(stamp, (0, "main"))[0]:
                busiest_zone[stamp] = (count, str(getattr(reading, "zone", "main")))

        peak_stamp = max(totals, key=lambda k: totals[k])
        return {
            "head_count": totals[peak_stamp],
            "zone": busiest_zone.get(peak_stamp, (0, "main"))[1],
            "at": peak_stamp,
        }

    @staticmethod
    def dwell_estimate(series: Sequence, attendees: int) -> Optional[float]:
        """Rough average dwell time in minutes = area under the curve / attendees."""
        if not series or attendees <= 0 or len(series) < 2:
            return None

        # Collapse zones so the integral is over total venue occupancy.
        by_stamp: dict = {}
        for reading in series:
            stamp = getattr(reading, "recorded_at", None)
            by_stamp[stamp] = by_stamp.get(stamp, 0) + int(getattr(reading, "head_count", 0))
        ordered = sorted(by_stamp.items())
        if len(ordered) < 2:
            return None

        person_minutes = 0.0
        for (prev_at, prev_count), (next_at, next_count) in zip(ordered, ordered[1:]):
            minutes = (next_at - prev_at).total_seconds() / 60.0
            if 0 < minutes <= 60:
                person_minutes += minutes * (prev_count + next_count) / 2
        return round(person_minutes / attendees, 1) if person_minutes else None


def build_counter(expected_peak: int, zones: Sequence[str] = ("main",), prefer_yolo: bool = False):
    if prefer_yolo:
        try:
            return YoloCrowdCounter()
        except Exception:
            pass
    return SimulatedCrowdCounter(expected_peak=expected_peak, zones=zones)


def minutes_between(start: datetime, end: datetime) -> int:
    return max(0, int(math.ceil((end - start).total_seconds() / 60)))


def sample_times(start: datetime, end: datetime, every_minutes: int = 5) -> list[datetime]:
    """Timestamps an edge device would report on, used to backfill demo data."""
    step = timedelta(minutes=max(1, every_minutes))
    times, cursor = [], start
    while cursor <= end:
        times.append(cursor)
        cursor += step
    return times
