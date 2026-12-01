"""Certificate service - issue and verify participation certificates.

A certificate is only issued against verified attendance, and carries an
HMAC verification hash so a third party can confirm authenticity through the
public verify endpoint without access to the database.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..config import Settings, get_settings
from ..data.models import Certificate, User
from ..data.repositories import Repositories
from ..gateway.security import certificate_hash, certificate_serial, constant_time_equals
from ..infrastructure.bus import TOPIC_NOTIFY, InProcessBus
from ..infrastructure.logging import get_logger

log = get_logger("scee.services.certificates")


class CertificateError(Exception):
    pass


class CertificateService:
    def __init__(
        self,
        repos: Repositories,
        bus: Optional[InProcessBus] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.repos = repos
        self.bus = bus
        self.settings = settings or get_settings()

    def issue(self, event_id: int, user_id: int) -> Certificate:
        event = self.repos.events.get(event_id)
        if event is None:
            raise CertificateError(f"Event {event_id} not found")
        if not event.issues_certificate:
            raise CertificateError("This event does not issue certificates")
        if self.repos.attendance.get(event_id, user_id) is None:
            raise CertificateError("Certificate requires verified attendance")

        existing = self.repos.certificates.get(event_id, user_id)
        if existing is not None:
            return existing

        serial = certificate_serial(event_id, user_id)
        certificate = self.repos.certificates.create(
            event_id=event_id, user_id=user_id, serial=serial,
            verification_hash=certificate_hash(serial, self.settings.jwt_secret),
        )
        self.repos.audit.log(
            "certificate.issued", actor_id=user_id, entity="certificate",
            entity_id=certificate.id, meta={"event_id": event_id, "serial": serial},
        )
        self.repos.commit()

        if self.bus:
            self.bus.publish(
                TOPIC_NOTIFY,
                {"user_id": user_id, "title": "Certificate ready",
                 "body": f"Your participation certificate for {event.title} is available "
                         f"(serial {serial}).",
                 "event_id": event_id},
            )
        return certificate

    def issue_for_event(self, event_id: int) -> int:
        """Bulk issue after an event completes - the scheduled path."""
        event = self.repos.events.get(event_id)
        if event is None or not event.issues_certificate:
            return 0
        issued = 0
        for record in self.repos.attendance.for_event(event_id):
            if self.repos.certificates.get(event_id, record.user_id) is None:
                try:
                    self.issue(event_id, record.user_id)
                    issued += 1
                except CertificateError:
                    continue
        if issued:
            log.info("issued %d certificate(s) for event %s", issued, event_id)
        return issued

    def issue_for_completed_events(self) -> int:
        """Scheduled job across every finished event."""
        total = 0
        for event in self.repos.events.past(limit=200):
            if event.issues_certificate:
                total += self.issue_for_event(event.id)
        return total

    def for_user(self, user_id: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for certificate in self.repos.certificates.for_user(user_id):
            event = self.repos.events.get(certificate.event_id)
            rows.append({
                "serial": certificate.serial,
                "event_id": certificate.event_id,
                "event_title": event.title if event else "Unknown event",
                "event_date": event.starts_at.isoformat() if event else None,
                "issued_at": certificate.issued_at.isoformat(),
                "verification_hash": certificate.verification_hash,
            })
        return rows

    def verify(self, serial: str) -> dict[str, Any]:
        """Public verification - no authentication required."""
        certificate = self.repos.certificates.by_serial(serial.strip())
        if certificate is None:
            return {"valid": False, "reason": "No certificate with that serial number."}

        expected = certificate_hash(certificate.serial, self.settings.jwt_secret)
        if not constant_time_equals(expected, certificate.verification_hash):
            return {"valid": False, "reason": "Verification hash does not match; "
                                              "this record may have been tampered with."}

        event = self.repos.events.get(certificate.event_id)
        holder = self.repos.users.get(certificate.user_id)
        return {
            "valid": True,
            "serial": certificate.serial,
            "holder_name": holder.name if holder else "Unknown",
            "event_title": event.title if event else "Unknown event",
            "event_date": event.starts_at.strftime("%d %B %Y") if event else None,
            "issued_at": certificate.issued_at.strftime("%d %B %Y"),
            "issuer": "Smart College Event Ecosystem",
        }

    def render_text(self, serial: str) -> str:
        """Plain-text certificate body - the printable artefact."""
        record = self.verify(serial)
        if not record.get("valid"):
            raise CertificateError(record.get("reason", "Invalid certificate"))
        lines = [
            "CERTIFICATE OF PARTICIPATION",
            "",
            "This certifies that",
            f"    {record['holder_name']}",
            "participated in",
            f"    {record['event_title']}",
            f"held on {record['event_date']}.",
            "",
            f"Serial: {record['serial']}",
            f"Issued: {record['issued_at']}",
            f"Verify at: /api/v1/certificates/verify/{record['serial']}",
        ]
        return "\n".join(lines)
