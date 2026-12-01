#!/usr/bin/env python3
"""Venue edge device agent.

This is the program that would run on a small box (Raspberry Pi, Jetson Nano)
mounted at a venue. It:

  1. reads frames from a camera,
  2. counts people **locally** with YOLO,
  3. discards the frame,
  4. posts only the aggregate count to SCEE, signed with the shared secret.

Run it with --simulate (the default when no camera is available) to drive the
dashboard without hardware.

Examples
--------
    # Simulated device for event 19 in venue 4, posting every 10 seconds
    python tools/edge_agent.py --event 19 --venue 4 --zones front rear --interval 10

    # Real camera, YOLO on device
    python tools/edge_agent.py --event 19 --venue 4 --camera 0 --model yolov8n.pt

Nothing but integers leaves this process: head count, entries, exits, zone and
device id. No frame, crop, embedding or identity is ever transmitted.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scee.ai.vision import SimulatedCrowdCounter  # noqa: E402


def sign(payload: dict, secret: str) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()


def post_reading(base_url: str, payload: dict, secret: str, timeout: float = 10.0) -> dict:
    import httpx

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/edge/occupancy",
        json=payload,
        headers={"X-Edge-Signature": sign(payload, secret)},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def fetch_event(base_url: str, event_id: int) -> dict:
    import httpx

    response = httpx.get(f"{base_url.rstrip('/')}/api/v1/events/{event_id}", timeout=10.0)
    response.raise_for_status()
    return response.json()


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)


def run_simulated(args) -> None:
    event = fetch_event(args.url, args.event)
    starts_at, ends_at = parse_iso(event["starts_at"]), parse_iso(event["ends_at"])
    expected_peak = args.peak or max(1, int(event["capacity"] * 0.75))

    counter = SimulatedCrowdCounter(expected_peak=expected_peak, zones=args.zones)
    print(f"[edge] simulating '{event['title']}' "
          f"({starts_at:%d %b %H:%M} - {ends_at:%H:%M}), peak~{expected_peak}, "
          f"zones={args.zones}, every {args.interval}s")
    print("[edge] posting aggregate counts only - no imagery is transmitted")

    sent = 0
    try:
        while args.count == 0 or sent < args.count:
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            if now > ends_at + timedelta(minutes=10):
                print("[edge] event finished; stopping")
                break

            for zone in args.zones:
                reading = counter.count(
                    event_id=args.event, starts_at=starts_at, ends_at=ends_at,
                    now=now, zone=zone, device_id=args.device,
                )
                payload = reading.as_payload(venue_id=args.venue, event_id=args.event)
                try:
                    result = post_reading(args.url, payload, args.secret)
                    print(f"[edge] {now:%H:%M:%S} {zone:>12}: {reading.head_count:4} people "
                          f"(+{reading.entries}/-{reading.exits}) "
                          f"density={result['density']}/sqm")
                except Exception as exc:
                    print(f"[edge] post failed: {exc}", file=sys.stderr)
            sent += 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[edge] stopped by operator")


def run_camera(args) -> None:  # pragma: no cover - requires hardware
    try:
        import cv2  # type: ignore

        from scee.ai.vision import YoloCrowdCounter
    except ImportError as exc:
        print(f"[edge] camera mode needs opencv-python and ultralytics: {exc}", file=sys.stderr)
        sys.exit(2)

    counter = YoloCrowdCounter(model_path=args.model, confidence=args.confidence)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"[edge] cannot open camera {args.camera}", file=sys.stderr)
        sys.exit(2)

    print(f"[edge] YOLO counting on camera {args.camera}; frames are processed and "
          "discarded locally")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("[edge] frame read failed; retrying", file=sys.stderr)
                time.sleep(args.interval)
                continue

            reading = counter.count(frame, zone=args.zones[0], device_id=args.device)
            del frame  # explicit: the image never leaves this scope

            payload = reading.as_payload(venue_id=args.venue, event_id=args.event)
            try:
                result = post_reading(args.url, payload, args.secret)
                print(f"[edge] {reading.head_count:4} people "
                      f"(+{reading.entries}/-{reading.exits}) "
                      f"density={result['density']}/sqm")
            except Exception as exc:
                print(f"[edge] post failed: {exc}", file=sys.stderr)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[edge] stopped by operator")
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SCEE venue edge device - local crowd counting, aggregate upload only",
    )
    parser.add_argument("--url", default=os.environ.get("SCEE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--secret", default=os.environ.get("SCEE_EDGE_SHARED_SECRET",
                                                           "edge-device-secret"))
    parser.add_argument("--event", type=int, required=True, help="Event id being monitored")
    parser.add_argument("--venue", type=int, required=True, help="Venue id of this device")
    parser.add_argument("--zones", nargs="+", default=["main"], help="Zones this device covers")
    parser.add_argument("--device", default="edge-01", help="Device identifier")
    parser.add_argument("--interval", type=float, default=10.0, help="Seconds between readings")
    parser.add_argument("--count", type=int, default=0, help="Stop after N cycles (0 = forever)")
    parser.add_argument("--peak", type=int, default=0, help="Override simulated peak occupancy")
    parser.add_argument("--camera", type=int, default=None, help="Camera index for YOLO mode")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights path")
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    if args.camera is not None:
        run_camera(args)
    else:
        run_simulated(args)


if __name__ == "__main__":
    main()
