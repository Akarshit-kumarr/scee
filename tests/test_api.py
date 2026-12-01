"""Integration tests over the HTTP surface - gateway, services and AI together."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from scee.data.seed import DEMO_PASSWORD
from scee.gateway.security import signature_for_payload

EDGE_SECRET = "test-edge-secret"


def _future(hours: int = 48) -> str:
    return (datetime.utcnow() + timedelta(hours=hours)).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# Operational probes
# --------------------------------------------------------------------------- #
class TestOps:
    def test_health(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_ready_reports_subsystems(self, client):
        body = client.get("/ready").json()
        assert body["ready"] is True
        assert body["checks"]["database"] == "ok"

    def test_openapi_schema_is_valid(self, client):
        schema = client.get("/openapi.json").json()
        assert schema["info"]["title"] == "Smart College Event Ecosystem"
        assert len(schema["paths"]) > 30

    def test_gateway_stamps_response_headers(self, client):
        response = client.get("/api/v1/events")
        assert response.headers["X-API-Version"] == "v1"
        assert "X-Request-ID" in response.headers
        assert "X-Response-Time-ms" in response.headers

    def test_security_headers(self, client):
        headers = client.get("/").headers
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"


# --------------------------------------------------------------------------- #
# Presentation layer
# --------------------------------------------------------------------------- #
class TestPages:
    @pytest.mark.parametrize("path", ["/", "/login", "/events", "/verify", "/architecture"])
    def test_public_pages_render(self, client, path):
        response = client.get(path)
        assert response.status_code == 200
        assert "<!doctype html>" in response.text.lower()

    def test_protected_pages_redirect_anonymous(self, client):
        for path in ("/dashboard", "/organizer", "/admin"):
            response = client.get(path, follow_redirects=False)
            assert response.status_code == 303
            assert response.headers["location"] == "/login"

    def test_static_assets_served(self, client):
        assert client.get("/static/css/app.css").status_code == 200
        assert client.get("/static/js/api.js").status_code == 200


# --------------------------------------------------------------------------- #
# Auth and RBAC
# --------------------------------------------------------------------------- #
class TestAuth:
    def test_login_returns_token_and_cookie(self, client):
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "student01@niu.edu.in", "password": DEMO_PASSWORD},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["token_type"] == "bearer"
        assert body["user"]["role"] == "student"
        assert "scee_token" in response.cookies

    def test_wrong_password_rejected(self, client):
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "student01@niu.edu.in", "password": "nope-nope-nope"},
        )
        assert response.status_code == 401

    def test_unknown_email_rejected_identically(self, client):
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "ghost@niu.edu.in", "password": "nope-nope-nope"},
        )
        assert response.status_code == 401
        assert response.json()["detail"] == "Incorrect email or password"

    def test_protected_endpoint_requires_token(self, client):
        client.cookies.clear()
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_garbage_token_rejected(self, client):
        response = client.get(
            "/api/v1/auth/me", headers={"Authorization": "Bearer not.a.jwt"}
        )
        assert response.status_code == 401

    def test_role_hierarchy_enforced(self, client, student_headers, organizer_headers,
                                     admin_headers):
        client.cookies.clear()
        assert client.get("/api/v1/analytics/dashboard",
                          headers=student_headers).status_code == 403
        assert client.get("/api/v1/analytics/dashboard",
                          headers=organizer_headers).status_code == 200
        assert client.get("/api/v1/admin/overview",
                          headers=organizer_headers).status_code == 403
        assert client.get("/api/v1/admin/overview",
                          headers=admin_headers).status_code == 200

    def test_registration_creates_student(self, client):
        response = client.post("/api/v1/auth/register", json={
            "name": "New Joiner", "email": "newjoiner@niu.edu.in",
            "password": "verysecret123", "department": "CSE", "year": 2,
            "interests": ["ai", "robotics"],
        })
        assert response.status_code == 201
        assert response.json()["user"]["role"] == "student"

    def test_duplicate_email_rejected(self, client):
        payload = {"name": "Dup", "email": "student01@niu.edu.in", "password": "verysecret123"}
        assert client.post("/api/v1/auth/register", json=payload).status_code == 409

    def test_invalid_email_rejected(self, client):
        response = client.post("/api/v1/auth/register", json={
            "name": "Bad", "email": "not-an-email", "password": "verysecret123",
        })
        assert response.status_code == 422

    def test_short_password_rejected(self, client):
        response = client.post("/api/v1/auth/register", json={
            "name": "Bad", "email": "shortpw@niu.edu.in", "password": "abc",
        })
        assert response.status_code == 422

    def test_profile_update_changes_interests(self, client, student_headers):
        response = client.patch("/api/v1/auth/me", headers=student_headers,
                                json={"interests": ["Robotics", " AI "]})
        assert response.json()["interests"] == ["robotics", "ai"]

    def test_data_export_covers_all_holdings(self, client, student_headers):
        body = client.get("/api/v1/auth/me/export", headers=student_headers).json()
        for key in ("profile", "registrations", "attendance", "certificates", "notifications"):
            assert key in body


# --------------------------------------------------------------------------- #
# Events and registration
# --------------------------------------------------------------------------- #
class TestEvents:
    def test_list_and_filter(self, client):
        events = client.get("/api/v1/events", params={"limit": 100}).json()
        assert len(events) > 0
        technical = client.get("/api/v1/events",
                               params={"category": "technical", "upcoming_only": False}).json()
        assert all(e["category"] == "technical" for e in technical)

    def test_search_matches_title(self, client):
        results = client.get("/api/v1/events",
                             params={"q": "hackathon", "upcoming_only": False}).json()
        assert results
        assert all("hackathon" in (e["title"] + e["description"]).lower() for e in results)

    def test_detail_includes_capacity_maths(self, client):
        events = client.get("/api/v1/events", params={"upcoming_only": False}).json()
        detail = client.get(f"/api/v1/events/{events[0]['id']}").json()
        assert detail["seats_taken"] + detail["seats_available"] >= detail["seats_taken"]
        assert detail["seats_available"] == max(
            0, detail["capacity"] - detail["seats_taken"]
        )

    def test_missing_event_404(self, client):
        assert client.get("/api/v1/events/999999").status_code == 404

    def test_student_cannot_create_event(self, client, student_headers):
        client.cookies.clear()
        response = client.post("/api/v1/events", headers=student_headers, json={
            "title": "Unauthorised", "category": "technical",
            "starts_at": _future(), "ends_at": _future(50),
        })
        assert response.status_code == 403

    def test_organizer_creates_event(self, client, organizer_headers):
        client.cookies.clear()
        response = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Pytest Integration Workshop",
            "description": "Writing tests that actually catch regressions.",
            "category": "workshop", "tags": ["testing", "python"],
            "department": "CSE", "starts_at": _future(72), "ends_at": _future(75),
            "capacity": 3,
        })
        assert response.status_code == 201
        assert response.json()["title"] == "Pytest Integration Workshop"

    def test_end_before_start_rejected(self, client, organizer_headers):
        client.cookies.clear()
        response = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Time Travel", "category": "other",
            "starts_at": _future(50), "ends_at": _future(48),
        })
        assert response.status_code == 422

    def test_capacity_over_venue_rejected(self, client, organizer_headers):
        client.cookies.clear()
        venues = client.get("/api/v1/venues").json()
        small = min(venues, key=lambda v: v["capacity"])
        response = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Too Big For The Room", "category": "other",
            "venue_id": small["id"], "capacity": small["capacity"] + 500,
            "starts_at": _future(80), "ends_at": _future(82),
        })
        assert response.status_code == 400

    def test_registration_waitlist_and_promotion(self, client, organizer_headers):
        """Fill a 2-seat event, waitlist the third student, then free a seat."""
        client.cookies.clear()
        created = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Tiny Capacity Lab", "category": "workshop",
            "starts_at": _future(96), "ends_at": _future(98), "capacity": 2,
        }).json()
        event_id = created["id"]

        tokens = []
        for n in (2, 3, 4):
            body = client.post("/api/v1/auth/login", json={
                "email": f"student{n:02d}@niu.edu.in", "password": DEMO_PASSWORD,
            }).json()
            tokens.append({"Authorization": f"Bearer {body['access_token']}"})

        client.cookies.clear()
        first = client.post(f"/api/v1/events/{event_id}/register", headers=tokens[0]).json()
        second = client.post(f"/api/v1/events/{event_id}/register", headers=tokens[1]).json()
        third = client.post(f"/api/v1/events/{event_id}/register", headers=tokens[2]).json()

        assert first["status"] == "confirmed"
        assert second["status"] == "confirmed"
        assert third["status"] == "waitlisted"
        assert third["waitlist_position"] == 1

        # Every confirmed registration carries its own check-in token.
        assert first["qr_token"] and first["qr_token"] != second["qr_token"]

        # Duplicate attempt is a conflict, not a second seat.
        assert client.post(f"/api/v1/events/{event_id}/register",
                           headers=tokens[0]).status_code == 409

        # Freeing a seat promotes the waitlisted student automatically.
        assert client.delete(f"/api/v1/events/{event_id}/register",
                             headers=tokens[0]).status_code == 200
        detail = client.get(f"/api/v1/events/{event_id}", headers=tokens[2]).json()
        assert detail["registration_status"] == "confirmed"
        assert detail["waitlist_count"] == 0

    def test_cannot_register_for_started_event(self, client, student_headers):
        client.cookies.clear()
        live = client.get("/api/v1/events/live").json()
        if not live:
            pytest.skip("no live event in the seeded window")
        response = client.post(f"/api/v1/events/{live[0]['id']}/register",
                               headers=student_headers)
        assert response.status_code == 409
        assert "closed" in response.json()["detail"].lower()

    def test_schedule_check_detects_double_booking(self, client, organizer_headers):
        client.cookies.clear()
        events = client.get("/api/v1/events", params={"upcoming_only": False,
                                                      "limit": 100}).json()
        booked = next(e for e in events if e["venue_id"])
        response = client.get("/api/v1/events/schedule/check", headers=organizer_headers,
                              params={"starts_at": booked["starts_at"],
                                      "ends_at": booked["ends_at"],
                                      "venue_id": booked["venue_id"]})
        body = response.json()
        assert body["has_conflicts"] and body["severity"] == "high"
        assert booked["id"] in body["overlapping_event_ids"]


# --------------------------------------------------------------------------- #
# Attendance, feedback, certificates
# --------------------------------------------------------------------------- #
class TestAttendanceAndFeedback:
    def test_feedback_requires_attendance(self, client, student_headers):
        client.cookies.clear()
        # Must be an event that has not started: the "upcoming" filter also
        # returns events running right now, which the seeded student may
        # already have attended - and then a 201 would be correct.
        now = datetime.utcnow()
        future = [e for e in client.get("/api/v1/events", params={"limit": 100}).json()
                  if datetime.fromisoformat(e["starts_at"]) > now]
        assert future, "seed produced no strictly future event"
        response = client.post(f"/api/v1/events/{future[0]['id']}/feedback",
                               headers=student_headers, json={"rating": 5, "comment": "Great"})
        assert response.status_code == 403
        assert "checked-in" in response.json()["detail"]

    def test_check_in_requires_registration(self, client, organizer_headers):
        client.cookies.clear()
        created = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Nobody Registered Here", "category": "other",
            "starts_at": _future(2), "ends_at": _future(4), "capacity": 10,
        }).json()
        response = client.post("/api/v1/events/check-in", headers=organizer_headers,
                               json={"event_id": created["id"], "method": "manual"})
        assert response.status_code == 400
        assert "registration" in response.json()["detail"].lower()

    def test_unknown_qr_rejected(self, client, organizer_headers):
        client.cookies.clear()
        response = client.post("/api/v1/events/check-in", headers=organizer_headers,
                               json={"qr_token": "totally-made-up", "method": "qr"})
        assert response.status_code == 400

    def test_check_in_requires_event_or_token(self, client, student_headers):
        client.cookies.clear()
        response = client.post("/api/v1/events/check-in", headers=student_headers,
                               json={"method": "manual"})
        assert response.status_code == 400

    def test_student_cannot_check_in_someone_else(self, client, student_headers):
        client.cookies.clear()
        events = client.get("/api/v1/events", params={"upcoming_only": False}).json()
        response = client.post("/api/v1/events/check-in", headers=student_headers,
                               json={"event_id": events[0]["id"], "user_id": 999,
                                     "method": "manual"})
        assert response.status_code in (400, 403)

    def test_feedback_analysis_shape(self, client):
        past = [e for e in client.get("/api/v1/events",
                                      params={"upcoming_only": False, "limit": 100}).json()
                if e["status"] == "completed"]
        for event in past:
            body = client.get(f"/api/v1/events/{event['id']}/feedback").json()
            if body["responses"]:
                assert 1 <= body["average_rating"] <= 5
                assert set(body["sentiment_split"]) == {"positive", "neutral", "negative"}
                assert isinstance(body["aspects"], dict)
                return
        pytest.skip("no event with feedback in the seeded data")

    def test_roster_is_organizer_only(self, client, student_headers, organizer_headers):
        client.cookies.clear()
        events = client.get("/api/v1/events", params={"upcoming_only": False,
                                                      "limit": 100}).json()
        owned = next(e for e in events
                     if client.get(f"/api/v1/events/{e['id']}/roster",
                                   headers=organizer_headers).status_code == 200)
        assert client.get(f"/api/v1/events/{owned['id']}/roster",
                          headers=student_headers).status_code == 403

    def test_certificate_lifecycle(self, client, student_headers):
        client.cookies.clear()
        certificates = client.get("/api/v1/certificates",
                                  headers=student_headers).json()["certificates"]
        if not certificates:
            pytest.skip("seeded student holds no certificates")
        serial = certificates[0]["serial"]

        public = client.get(f"/api/v1/certificates/verify/{serial}").json()
        assert public["valid"] is True
        assert public["issuer"] == "Smart College Event Ecosystem"

        forged = client.get("/api/v1/certificates/verify/SCEE-00000-00000-FAKE00").json()
        assert forged["valid"] is False

        body = client.get(f"/api/v1/certificates/{serial}/text",
                          headers=student_headers).json()["body"]
        assert "CERTIFICATE OF PARTICIPATION" in body

    def test_cannot_read_another_students_certificate(self, client, student_headers):
        client.cookies.clear()
        other = client.post("/api/v1/auth/login", json={
            "email": "student05@niu.edu.in", "password": DEMO_PASSWORD}).json()
        mine = client.get("/api/v1/certificates", headers=student_headers).json()["certificates"]
        if not mine:
            pytest.skip("no certificate to test against")
        response = client.get(
            f"/api/v1/certificates/{mine[0]['serial']}/text",
            headers={"Authorization": f"Bearer {other['access_token']}"},
        )
        assert response.status_code == 403


# --------------------------------------------------------------------------- #
# Edge ingest
# --------------------------------------------------------------------------- #
class TestEdgeIngest:
    @staticmethod
    def _payload(client):
        events = client.get("/api/v1/events", params={"upcoming_only": False,
                                                      "limit": 100}).json()
        event = next(e for e in events if e["venue_id"])
        return {"venue_id": event["venue_id"], "event_id": event["id"], "zone": "main",
                "head_count": 42, "entries": 5, "exits": 1, "device_id": "pytest-edge"}

    def test_unsigned_rejected(self, client):
        assert client.post("/api/v1/edge/occupancy",
                           json=self._payload(client)).status_code == 401

    def test_wrong_signature_rejected(self, client):
        payload = self._payload(client)
        response = client.post("/api/v1/edge/occupancy", json=payload,
                               headers={"X-Edge-Signature": "0" * 64})
        assert response.status_code == 401

    def test_signed_accepted_and_density_computed(self, client):
        payload = self._payload(client)
        signature = signature_for_payload(payload, EDGE_SECRET)
        response = client.post("/api/v1/edge/occupancy", json=payload,
                               headers={"X-Edge-Signature": signature})
        assert response.status_code == 201
        body = response.json()
        assert body["head_count"] == 42
        assert body["density"] > 0
        assert body["device_id"] == "pytest-edge"

    def test_event_venue_mismatch_rejected(self, client):
        payload = self._payload(client)
        venues = client.get("/api/v1/venues").json()
        other = next(v for v in venues if v["id"] != payload["venue_id"])
        payload["venue_id"] = other["id"]
        response = client.post("/api/v1/edge/occupancy", json=payload,
                               headers={"X-Edge-Signature": signature_for_payload(
                                   payload, EDGE_SECRET)})
        assert response.status_code == 400

    def test_negative_head_count_rejected(self, client):
        payload = self._payload(client)
        payload["head_count"] = -5
        response = client.post("/api/v1/edge/occupancy", json=payload,
                               headers={"X-Edge-Signature": signature_for_payload(
                                   payload, EDGE_SECRET)})
        assert response.status_code == 422

    def test_live_status_exposes_aggregates_only(self, client):
        payload = self._payload(client)
        client.post("/api/v1/edge/occupancy", json=payload,
                    headers={"X-Edge-Signature": signature_for_payload(payload, EDGE_SECRET)})
        body = client.get(f"/api/v1/events/{payload['event_id']}/live").json()
        assert "occupancy" in body and "reconciliation" in body
        # No per-person data may appear anywhere in an occupancy response.
        serialised = json.dumps(body)
        assert "email" not in serialised and "user_id" not in serialised


# --------------------------------------------------------------------------- #
# AI endpoints
# --------------------------------------------------------------------------- #
class TestAI:
    def test_recommendations_personalised_and_explained(self, client, student_headers):
        client.cookies.clear()
        rows = client.get("/api/v1/recommendations", params={"limit": 5},
                          headers=student_headers).json()
        assert rows
        for row in rows:
            assert 0 <= row["score"] <= 1
            assert row["reasons"]
            assert set(row["components"]) == {"collaborative", "content", "context",
                                              "popularity"}
        assert rows == sorted(rows, key=lambda r: r["score"], reverse=True)

    def test_recommendations_exclude_existing_registrations(self, client, student_headers):
        client.cookies.clear()
        registered = {r["event_id"] for r in client.get(
            "/api/v1/me/registrations", headers=student_headers).json()}
        recommended = {r["event"]["id"] for r in client.get(
            "/api/v1/recommendations", params={"limit": 20},
            headers=student_headers).json()}
        assert not (registered & recommended)

    def test_recommendations_require_auth(self, client):
        client.cookies.clear()
        assert client.get("/api/v1/recommendations").status_code == 401

    def test_chat_answers_from_knowledge_base(self, client):
        body = client.post("/api/v1/chat",
                           json={"message": "How do I get my certificate?"}).json()
        assert body["escalated"] is False
        assert body["confidence"] > 0.35
        assert body["sources"]
        assert "attendance" in body["answer"].lower() or "certificate" in body["answer"].lower()

    def test_chat_escalates_out_of_scope(self, client):
        body = client.post("/api/v1/chat",
                           json={"message": "What is the capital of Brazil?"}).json()
        assert body["escalated"] is True
        assert body["sources"] == []

    def test_chat_escalates_on_incidental_keyword_match(self, client):
        """A single shared word must not buy a confident answer.

        "football" appears in a campus event title, so cosine similarity alone
        rated this highly; the query-coverage gate rejects it because four of
        the five question terms are absent from the matched passage.
        """
        body = client.post("/api/v1/chat",
                           json={"message": "Who won the 1998 football world cup?"}).json()
        assert body["escalated"] is True
        assert body["sources"] == []

    def test_chat_greeting_is_instant(self, client):
        body = client.post("/api/v1/chat", json={"message": "hi"}).json()
        assert body["confidence"] == 1.0
        assert body["generated_by"] == "rule"

    def test_chat_localises_escalation(self, client):
        body = client.post("/api/v1/chat",
                           json={"message": "zzzz qqqq xxxx", "language": "hi"}).json()
        assert body["escalated"] is True
        assert any("ऀ" <= ch <= "ॿ" for ch in body["answer"])

    def test_chat_logs_are_redacted(self, client, admin_headers):
        client.post("/api/v1/chat",
                    json={"message": "my email is leak@test.com, call 9876543210"})
        client.cookies.clear()
        escalations = client.get("/api/v1/admin/overview",
                                 headers=admin_headers).json()["escalations"]
        for turn in escalations:
            assert "leak@test.com" not in turn["question"]
            assert "9876543210" not in turn["question"]

    def test_similar_events(self, client):
        events = client.get("/api/v1/events", params={"upcoming_only": False}).json()
        rows = client.get(f"/api/v1/events/{events[0]['id']}/similar").json()
        assert all(r["event"]["id"] != events[0]["id"] for r in rows)

    def test_supported_languages(self, client):
        codes = {lang["code"] for lang in client.get("/api/v1/chat/languages").json()["supported"]}
        assert {"en", "hi", "ta", "te", "mr", "bn"} <= codes


# --------------------------------------------------------------------------- #
# Analytics and reports
# --------------------------------------------------------------------------- #
class TestAnalytics:
    def test_dashboard_kpis_are_consistent(self, client, organizer_headers):
        client.cookies.clear()
        k = client.get("/api/v1/analytics/dashboard", headers=organizer_headers).json()
        assert k["total_events"] > 0
        assert 0 <= k["attendance_rate"] <= 1
        assert abs((k["attendance_rate"] + k["no_show_rate"]) - 1.0) < 0.01
        assert 0 <= k["engagement_score"] <= 100

    def test_dashboard_is_cached(self, client, organizer_headers):
        client.cookies.clear()
        first = client.get("/api/v1/analytics/dashboard", headers=organizer_headers).json()
        second = client.get("/api/v1/analytics/dashboard", headers=organizer_headers).json()
        assert first == second

    def test_forecast_bounds(self, client, organizer_headers):
        client.cookies.clear()
        body = client.get("/api/v1/analytics/forecast", params={"limit": 8},
                          headers=organizer_headers).json()
        assert body["forecasts"]
        for row in body["forecasts"]:
            assert 0 <= row["predicted_attendance"] <= row["capacity"]
            assert 0 <= row["predicted_no_show_rate"] <= 1
            assert row["drivers"]

    def test_forecast_404_for_missing_event(self, client, organizer_headers):
        client.cookies.clear()
        assert client.get("/api/v1/analytics/forecast/999999",
                          headers=organizer_headers).status_code == 404

    def test_resource_plan_sections(self, client, organizer_headers):
        client.cookies.clear()
        upcoming = client.get("/api/v1/events").json()
        body = client.get(f"/api/v1/analytics/resource-plan/{upcoming[0]['id']}",
                          headers=organizer_headers).json()
        assert {"forecast", "resources", "budget"} <= set(body)
        assert body["resources"]["volunteers"] >= 2

    def test_funnel_is_monotonic(self, client, organizer_headers):
        client.cookies.clear()
        stages = client.get("/api/v1/analytics/breakdown",
                            headers=organizer_headers).json()["funnel"]["stages"]
        counts = [s["count"] for s in stages]
        assert counts == sorted(counts, reverse=True)

    def test_report_contains_every_section(self, client, organizer_headers):
        client.cookies.clear()
        events = client.get("/api/v1/events", params={"upcoming_only": False,
                                                      "limit": 100}).json()
        completed = [e for e in events if e["status"] == "completed"]
        for event in completed:
            response = client.get(f"/api/v1/reports/{event['id']}",
                                  params={"regenerate": True}, headers=organizer_headers)
            if response.status_code != 200:
                continue
            body = response.json()
            payload = body["payload"]
            assert body["narrative"]
            for section in ("event", "attendance", "occupancy", "feedback",
                            "operations", "benchmarks", "recommendations"):
                assert section in payload
            assert payload["recommendations"]
            assert payload["attendance"]["checked_in"] <= \
                payload["attendance"]["confirmed_registrations"]
            return
        pytest.skip("no completed event available")

    def test_student_summary(self, client, student_headers):
        client.cookies.clear()
        body = client.get("/api/v1/analytics/me", headers=student_headers).json()
        assert body["registrations"] >= body["confirmed"]
        assert body["certificates"] >= 0


# --------------------------------------------------------------------------- #
# Notifications and admin
# --------------------------------------------------------------------------- #
class TestNotificationsAndAdmin:
    def test_registration_emits_notification(self, client, organizer_headers):
        client.cookies.clear()
        created = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": "Notification Probe", "category": "other",
            "starts_at": _future(120), "ends_at": _future(122), "capacity": 5,
        }).json()

        token = client.post("/api/v1/auth/login", json={
            "email": "student09@niu.edu.in", "password": DEMO_PASSWORD}).json()
        headers = {"Authorization": f"Bearer {token['access_token']}"}
        client.cookies.clear()
        client.post(f"/api/v1/events/{created['id']}/register", headers=headers)

        # The bus consumer runs on a worker thread; poll briefly.
        import time
        for _ in range(50):
            body = client.get("/api/v1/me/notifications", headers=headers).json()
            if any(n["event_id"] == created["id"] for n in body["notifications"]):
                return
            time.sleep(0.1)
        pytest.fail("registration notification was never delivered")

    def test_mark_notifications_read(self, client, student_headers):
        client.cookies.clear()
        client.post("/api/v1/me/notifications/read", headers=student_headers)
        body = client.get("/api/v1/me/notifications", headers=student_headers).json()
        assert body["unread"] == 0

    def test_audit_trail_records_actions(self, client, admin_headers):
        client.cookies.clear()
        entries = client.get("/api/v1/admin/audit", params={"limit": 100},
                             headers=admin_headers).json()["entries"]
        actions = {e["action"] for e in entries}
        assert actions & {"auth.login", "event.created", "registration.created"}

    def test_admin_overview_reports_model_health(self, client, admin_headers):
        client.cookies.clear()
        body = client.get("/api/v1/admin/overview", headers=admin_headers).json()
        models = body["ml"]["models"]
        assert models["recommender"]["events_indexed"] > 0
        assert models["evara"]["documents_indexed"] > 0
        assert "sample_size" in models["forecaster"]

    def test_role_change(self, client, admin_headers):
        client.cookies.clear()
        users = client.get("/api/v1/admin/users", params={"role": "student"},
                           headers=admin_headers).json()["users"]
        target = users[-1]
        assert client.post(f"/api/v1/admin/users/{target['id']}/role",
                           params={"role": "organizer"},
                           headers=admin_headers).json()["role"] == "organizer"
        client.post(f"/api/v1/admin/users/{target['id']}/role",
                    params={"role": "student"}, headers=admin_headers)

    def test_invalid_role_rejected(self, client, admin_headers):
        client.cookies.clear()
        assert client.post("/api/v1/admin/users/1/role", params={"role": "superuser"},
                           headers=admin_headers).status_code == 400

    def test_model_refresh(self, client, organizer_headers):
        client.cookies.clear()
        body = client.post("/api/v1/models/refresh", headers=organizer_headers).json()
        assert body["events"] > 0
        assert body["duration_ms"] >= 0


# --------------------------------------------------------------------------- #
# Waitlist promotion - regression cover for the non-terminating loop
# --------------------------------------------------------------------------- #
class TestWaitlistPromotion:
    """`promote_waitlist` used to re-query inside its loop.

    With autoflush disabled, the status change was invisible to the next
    SELECT, so the same waitlisted row was promoted forever - the request hung
    and notifications were published without bound. These tests pin the
    termination and the exact promotion arithmetic.
    """

    @staticmethod
    def _headers(client, index: int) -> dict:
        body = client.post("/api/v1/auth/login", json={
            "email": f"student{index:02d}@niu.edu.in", "password": DEMO_PASSWORD,
        }).json()
        return {"Authorization": f"Bearer {body['access_token']}"}

    def _event_with_waitlist(self, client, organizer_headers, capacity: int,
                             signups: int, title: str):
        """Create an over-subscribed event and return (event_id, headers list)."""
        client.cookies.clear()
        event = client.post("/api/v1/events", headers=organizer_headers, json={
            "title": title, "category": "workshop", "capacity": capacity,
            "starts_at": _future(200), "ends_at": _future(202),
        }).json()

        headers = [self._headers(client, n) for n in range(2, 2 + signups)]
        client.cookies.clear()
        statuses = [
            client.post(f"/api/v1/events/{event['id']}/register", headers=h).json()["status"]
            for h in headers
        ]
        assert statuses[:capacity] == ["confirmed"] * capacity
        assert statuses[capacity:] == ["waitlisted"] * (signups - capacity)
        return event["id"], headers

    def test_single_cancellation_promotes_exactly_one(self, client, organizer_headers):
        event_id, headers = self._event_with_waitlist(
            client, organizer_headers, capacity=2, signups=5,
            title="Waitlist Promotion Probe",
        )

        client.delete(f"/api/v1/events/{event_id}/register", headers=headers[0])

        detail = client.get(f"/api/v1/events/{event_id}", headers=headers[2]).json()
        assert detail["registration_status"] == "confirmed", "first in line was not promoted"
        assert detail["seats_taken"] == 2, "capacity was exceeded by promotion"
        assert detail["waitlist_count"] == 2, "too many students were promoted"

        # The students further down the queue stay put, renumbered from 1.
        positions = []
        for h in headers[3:]:
            row = next(r for r in client.get("/api/v1/me/registrations", headers=h).json()
                       if r["event_id"] == event_id)
            assert row["status"] == "waitlisted"
            positions.append(row["waitlist_position"])
        assert sorted(positions) == [1, 2], f"waitlist not resequenced: {positions}"

    def test_promoted_student_keeps_a_usable_qr_token(self, client, organizer_headers):
        event_id, headers = self._event_with_waitlist(
            client, organizer_headers, capacity=1, signups=3,
            title="Waitlist QR Probe",
        )
        client.delete(f"/api/v1/events/{event_id}/register", headers=headers[0])

        row = next(r for r in client.get("/api/v1/me/registrations", headers=headers[1]).json()
                   if r["event_id"] == event_id)
        assert row["status"] == "confirmed"
        assert row["qr_token"]
        assert row["waitlist_position"] is None

    def test_capacity_increase_promotes_multiple(self, client, organizer_headers):
        event_id, headers = self._event_with_waitlist(
            client, organizer_headers, capacity=2, signups=6,
            title="Capacity Increase Probe",
        )

        client.cookies.clear()
        response = client.patch(f"/api/v1/events/{event_id}", headers=organizer_headers,
                                json={"capacity": 5})
        assert response.status_code == 200

        detail = client.get(f"/api/v1/events/{event_id}").json()
        assert detail["seats_taken"] == 5, "capacity increase did not fill all freed seats"
        assert detail["waitlist_count"] == 1

    def test_promotion_is_idempotent(self, client, organizer_headers):
        """Re-running promotion with no free seats must not change anything."""
        event_id, headers = self._event_with_waitlist(
            client, organizer_headers, capacity=2, signups=4,
            title="Idempotent Promotion Probe",
        )
        before = client.get(f"/api/v1/events/{event_id}").json()

        # A waitlisted student cancelling frees no confirmed seat.
        client.delete(f"/api/v1/events/{event_id}/register", headers=headers[3])

        after = client.get(f"/api/v1/events/{event_id}").json()
        assert after["seats_taken"] == before["seats_taken"]
        assert after["waitlist_count"] == before["waitlist_count"] - 1
