"""Unit tests for the AI modules, security primitives and infrastructure."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from scee.ai.forecasting import (
    AttendanceForecaster,
    detect_conflicts,
    engagement_score,
    forecast_budget,
    plan_resources,
    trend,
)
from scee.ai.sentiment import LexiconSentimentAnalyzer, label_for, summarise_aspects
from scee.ai.vision import OccupancyAnalyzer, SimulatedCrowdCounter, sample_times
from scee.data.vectorstore import Document, LocalVectorIndex, tokenize
from scee.gateway.security import (
    TokenError,
    certificate_hash,
    create_access_token,
    hash_password,
    needs_rehash,
    signature_for_payload,
    verify_password,
    verify_token,
)
from scee.infrastructure.bus import InProcessBus
from scee.infrastructure.cache import MemoryCache
from scee.gateway.ratelimit import SlidingWindowRateLimiter


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
class TestSecurity:
    def test_password_round_trip(self):
        stored = hash_password("CorrectHorse1")
        assert verify_password("CorrectHorse1", stored)
        assert not verify_password("correcthorse1", stored)
        assert not verify_password("", stored)

    def test_hashes_are_salted(self):
        assert hash_password("samepassword") != hash_password("samepassword")

    def test_short_password_rejected(self):
        with pytest.raises(ValueError):
            hash_password("short")

    def test_corrupt_hash_fails_closed(self):
        assert not verify_password("anything", "not-a-valid-hash")
        assert needs_rehash("garbage")

    def test_jwt_round_trip(self):
        token, ttl = create_access_token(
            user_id=42, role="organizer", email="a@b.edu", name="A B",
            secret="s3cret", ttl_minutes=10,
        )
        claims = verify_token(token, "s3cret")
        assert (claims.sub, claims.role, ttl) == (42, "organizer", 600)

    def test_jwt_rejects_wrong_secret(self):
        token, _ = create_access_token(
            user_id=1, role="student", email="a@b.edu", name="A", secret="right"
        )
        with pytest.raises(TokenError):
            verify_token(token, "wrong")

    def test_jwt_rejects_tampered_payload(self):
        token, _ = create_access_token(
            user_id=1, role="student", email="a@b.edu", name="A", secret="k"
        )
        header, payload, signature = token.split(".")
        forged = f"{header}.{payload[:-4]}AAAA.{signature}"
        with pytest.raises(TokenError):
            verify_token(forged, "k")

    def test_expired_token_rejected(self):
        token, _ = create_access_token(
            user_id=1, role="student", email="a@b.edu", name="A", secret="k",
            ttl_minutes=-1,
        )
        with pytest.raises(TokenError, match="expired"):
            verify_token(token, "k")

    def test_certificate_hash_is_deterministic_and_keyed(self):
        assert certificate_hash("SCEE-1", "k") == certificate_hash("SCEE-1", "k")
        assert certificate_hash("SCEE-1", "k") != certificate_hash("SCEE-1", "other")

    def test_edge_signature_is_order_independent(self):
        a = {"venue_id": 1, "head_count": 10}
        b = {"head_count": 10, "venue_id": 1}
        assert signature_for_payload(a, "s") == signature_for_payload(b, "s")


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
class TestVectorStore:
    @pytest.fixture()
    def index(self):
        ix = LocalVectorIndex()
        ix.upsert([
            Document("a", "AI and machine learning bootcamp with python", {"kind": "event"}),
            Document("b", "Cultural fest with dance music and drama", {"kind": "event"}),
            Document("c", "Register for an event from the event page", {"kind": "faq"}),
        ])
        return ix

    def test_ranks_relevant_document_first(self, index):
        assert index.query("python machine learning")[0].doc_id == "a"
        assert index.query("dancing and music")[0].doc_id == "b"

    def test_morphological_variants_match(self, index):
        assert index.query("registration")[0].doc_id == "c"

    def test_unrelated_query_returns_nothing(self, index):
        assert index.query("quantum chromodynamics zzz") == []

    def test_metadata_filter(self, index):
        assert [m.doc_id for m in index.query("event", where={"kind": "faq"})] == ["c"]

    def test_upsert_replaces_without_duplicating(self, index):
        index.upsert([Document("a", "completely different content now")])
        assert len(index) == 3

    def test_delete_removes_document(self, index):
        index.delete("a")
        assert len(index) == 2
        assert all(m.doc_id != "a" for m in index.query("python"))

    def test_tokenizer_drops_stopwords(self):
        assert "the" not in tokenize("the event is on the ground")


# --------------------------------------------------------------------------- #
# Sentiment
# --------------------------------------------------------------------------- #
class TestSentiment:
    @pytest.fixture()
    def analyzer(self):
        return LexiconSentimentAnalyzer()

    def test_positive(self, analyzer):
        result = analyzer.analyze("Excellent session, very informative and well organised", 5)
        assert result.label == "positive" and result.score > 0.3

    def test_negative(self, analyzer):
        result = analyzer.analyze("Terrible. Disorganised, started late and the hall was crowded", 1)
        assert result.label == "negative" and result.score < -0.3

    def test_negation_flips_polarity(self, analyzer):
        positive = analyzer.analyze("The session was good", 4)
        negated = analyzer.analyze("The session was not good", 2)
        assert negated.score < positive.score

    def test_intensifier_amplifies(self, analyzer):
        plain = analyzer.analyze("The speaker was good")
        strong = analyzer.analyze("The speaker was extremely good")
        assert strong.score > plain.score

    def test_aspect_attribution(self, analyzer):
        result = analyzer.analyze(
            "The speaker was knowledgeable but the venue was crowded and uncomfortable", 3
        )
        assert result.aspects["speaker"].label == "positive"
        assert result.aspects["venue"].label == "negative"

    def test_contrastive_clause_does_not_leak(self, analyzer):
        result = analyzer.analyze(
            "Content was good but the organisation was disorganised and rude", 3
        )
        assert result.aspects["organisation"].label == "negative"
        assert "good" not in result.aspects["organisation"].evidence

    def test_time_management_aspect(self, analyzer):
        result = analyzer.analyze("It started 40 minutes late and the breaks were rushed", 2)
        assert result.aspects["time_management"].label == "negative"

    def test_empty_comment_falls_back_to_rating(self, analyzer):
        assert analyzer.analyze("", 5).label == "positive"
        assert analyzer.analyze("", 1).label == "negative"
        assert analyzer.analyze("", None).label == "neutral"

    def test_label_thresholds(self):
        assert label_for(0.5) == "positive"
        assert label_for(-0.5) == "negative"
        assert label_for(0.0) == "neutral"

    def test_rollup_orders_worst_first(self, analyzer):
        results = [
            analyzer.analyze("The venue was terrible and crowded", 1),
            analyzer.analyze("The speaker was excellent and clear", 5),
        ]
        summary = summarise_aspects(results)
        assert list(summary)[0] == "venue"


# --------------------------------------------------------------------------- #
# Vision / occupancy
# --------------------------------------------------------------------------- #
class TestVision:
    def test_simulated_curve_peaks_mid_event(self):
        counter = SimulatedCrowdCounter(expected_peak=100)
        start = datetime(2026, 11, 4, 10, 0)
        end = start + timedelta(hours=2)
        early = counter.count(event_id=1, starts_at=start, ends_at=end,
                              now=start - timedelta(minutes=25)).head_count
        middle = counter.count(event_id=1, starts_at=start, ends_at=end,
                               now=start + timedelta(minutes=60)).head_count
        assert early < middle
        assert 70 <= middle <= 120

    def test_simulation_is_deterministic(self):
        start = datetime(2026, 11, 4, 10, 0)
        end = start + timedelta(hours=2)
        kwargs = dict(event_id=7, starts_at=start, ends_at=end, now=start + timedelta(minutes=30))
        first = SimulatedCrowdCounter(expected_peak=80).count(**kwargs).head_count
        second = SimulatedCrowdCounter(expected_peak=80).count(**kwargs).head_count
        assert first == second

    def test_density_bands(self):
        analyzer = OccupancyAnalyzer()
        assert analyzer.band_for(0.5) == "comfortable"
        assert analyzer.band_for(1.5) == "busy"
        assert analyzer.band_for(2.5) == "crowded"
        assert analyzer.band_for(5.0) == "critical"

    def test_status_sums_zones_and_alerts_over_capacity(self):
        class R:
            def __init__(self, zone, count):
                self.zone, self.head_count, self.entries, self.exits = zone, count, 0, 0

        analyzer = OccupancyAnalyzer()
        status = analyzer.status([R("front", 60), R("rear", 70)], capacity=100)
        assert status.head_count == 130
        assert status.occupancy_percent == 130.0
        assert status.alert and "capacity" in status.alert

    def test_empty_readings(self):
        status = OccupancyAnalyzer().status([], capacity=100)
        assert status.head_count == 0 and status.band == "empty"

    def test_reconciliation_flags_gap(self):
        analyzer = OccupancyAnalyzer()
        assert "agree" in analyzer.reconcile(100, 105)["note"]
        assert "walk-ins" in analyzer.reconcile(60, 100)["note"]
        assert "early departures" in analyzer.reconcile(100, 60)["note"]
        assert analyzer.reconcile(50, 0)["gap"] == 0

    def test_peak_window_sums_zones_at_same_instant(self):
        class R:
            def __init__(self, zone, count, at):
                self.zone, self.head_count, self.recorded_at = zone, count, at

        t1 = datetime(2026, 11, 4, 10, 0)
        t2 = datetime(2026, 11, 4, 10, 10)
        series = [R("a", 30, t1), R("b", 30, t1), R("a", 50, t2), R("b", 5, t2)]
        peak = OccupancyAnalyzer().peak_window(series)
        # t1 totals 60, t2 totals 55 - the single largest reading (50) is at t2.
        assert peak["head_count"] == 60 and peak["at"] == t1

    def test_sample_times_spacing(self):
        start = datetime(2026, 11, 4, 10, 0)
        times = sample_times(start, start + timedelta(hours=1), every_minutes=15)
        assert len(times) == 5


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
class TestForecasting:
    @staticmethod
    def _history(n=14):
        now = datetime(2026, 11, 4, 18, 0)
        rows = []
        for i in range(n):
            registered = 60 + i * 10
            rows.append({
                "event_id": i, "category": "technical" if i % 2 else "cultural",
                "capacity": registered + 40, "starts_at": now - timedelta(days=i * 3),
                "is_paid": i % 4 == 0, "registered": registered,
                "attended": int(registered * 0.7),
            })
        return rows

    def test_fits_regression_with_enough_history(self):
        forecaster = AttendanceForecaster().fit(self._history())
        assert forecaster.stats["has_regression"]
        assert forecaster.stats["sample_size"] == 14

    def test_falls_back_to_base_rate_when_sparse(self):
        forecaster = AttendanceForecaster().fit(self._history(3))
        result = forecaster.predict(event_id=1, registered=100, capacity=150,
                                    category="technical")
        assert not forecaster.stats["has_regression"]
        assert "base-rate" in result.method
        assert 0 < result.predicted_attendance <= 150

    def test_cold_start_uses_prior(self):
        result = AttendanceForecaster().fit([]).predict(
            event_id=1, registered=100, capacity=120, category="unknown"
        )
        assert result.method == "prior-base-rate"
        assert result.confidence <= 0.35

    def test_prediction_never_exceeds_capacity(self):
        forecaster = AttendanceForecaster().fit(self._history())
        result = forecaster.predict(event_id=1, registered=500, capacity=50,
                                    category="technical")
        assert result.predicted_attendance <= 50

    def test_paid_events_predict_higher_show_rate(self):
        forecaster = AttendanceForecaster().fit(self._history())
        free = forecaster.predict(event_id=1, registered=100, capacity=200,
                                  category="technical", is_paid=False)
        paid = forecaster.predict(event_id=2, registered=100, capacity=200,
                                  category="technical", is_paid=True)
        assert paid.predicted_attendance >= free.predicted_attendance

    def test_resource_plan_scales_and_respects_venue(self):
        plan = plan_resources(200, duration_hours=3, venue_capacity=150)
        assert plan.seating == 150
        assert plan.volunteers == 5
        assert any("exceeds venue capacity" in note for note in plan.notes)

    def test_short_session_skips_catering(self):
        plan = plan_resources(100, duration_hours=1.0)
        assert plan.catering_units == 0

    def test_budget_break_even(self):
        result = forecast_budget(100, ticket_price=200, per_head_cost=120, fixed_cost=4000)
        assert result["break_even_attendance"] == 50
        assert result["projected_net"] == 200 * 100 - (120 * 100 + 4000)

    def test_budget_flags_unsustainable_pricing(self):
        result = forecast_budget(100, ticket_price=50, per_head_cost=120)
        assert result["break_even_attendance"] is None
        assert "sponsorship" in result["note"]

    def test_conflict_detection_severity(self):
        class E:
            title, starts_at, ends_at = "Clash", "x", "y"

        start = datetime(2026, 11, 10, 11, 0)
        result = detect_conflicts(start, start + timedelta(hours=2), overlapping_events=[E()])
        assert result["severity"] == "high" and result["has_conflicts"]

    def test_clear_slot_has_no_conflicts(self):
        start = datetime(2026, 11, 7, 17, 0)   # Saturday evening
        result = detect_conflicts(start, start + timedelta(hours=2))
        assert not result["has_conflicts"]

    def test_class_hours_flagged_medium(self):
        start = datetime(2026, 11, 10, 11, 0)  # Tuesday 11:00
        result = detect_conflicts(start, start + timedelta(hours=1))
        assert result["severity"] == "medium"
        assert any(i["type"] == "class_hours" for i in result["issues"])

    def test_engagement_score_bounds(self):
        low = engagement_score(attendance_rate=0, average_rating=1,
                               feedback_response_rate=0, sentiment_score=-1)
        high = engagement_score(attendance_rate=1, average_rating=5,
                                feedback_response_rate=1, sentiment_score=1)
        assert 0 <= low < high <= 100

    def test_trend_direction(self):
        assert trend([1, 2, 3, 4, 5])["direction"] == "up"
        assert trend([5, 4, 3, 2, 1])["direction"] == "down"
        assert trend([3, 3, 3])["direction"] == "flat"
        assert trend([1])["direction"] == "flat"


# --------------------------------------------------------------------------- #
# Infrastructure
# --------------------------------------------------------------------------- #
class TestInfrastructure:
    def test_cache_hit_and_miss(self):
        cache = MemoryCache()
        assert cache.get("k") is None
        cache.set("k", {"v": 1}, ttl=60)
        assert cache.get("k") == {"v": 1}
        assert cache.stats()["hits"] == 1

    def test_cache_expiry(self):
        cache = MemoryCache()
        cache.set("k", 1, ttl=-1)
        assert cache.get("k") is None

    def test_cache_prefix_clear(self):
        cache = MemoryCache()
        cache.set("a:1", 1, 60)
        cache.set("a:2", 2, 60)
        cache.set("b:1", 3, 60)
        cache.clear_prefix("a:")
        assert cache.get("a:1") is None and cache.get("b:1") == 3

    def test_bus_delivers_to_subscribers(self):
        bus = InProcessBus()
        received = []
        bus.subscribe("topic", lambda m: received.append(m.payload))
        bus.start()
        bus.publish("topic", {"n": 1})
        bus.drain()
        bus.stop()
        assert received == [{"n": 1}]

    def test_bus_isolates_handler_failures(self):
        bus = InProcessBus()
        received = []
        bus.subscribe("t", lambda m: (_ for _ in ()).throw(RuntimeError("boom")))
        bus.subscribe("t", lambda m: received.append(m.payload))
        bus.start()
        bus.publish("t", {"n": 2})
        bus.drain()
        bus.stop()
        assert received == [{"n": 2}]

    def test_rate_limiter_window(self):
        limiter = SlidingWindowRateLimiter(3)
        assert [limiter.check("ip")[0] for _ in range(5)] == [True, True, True, False, False]
        assert limiter.check("other-ip")[0] is True


class TestSambaNovaProvider:
    def _settings(self, **overrides):
        from scee.config import Settings

        values = dict(
            llm_provider="sambanova", llm_api_key="test-key",
            llm_model="Meta-Llama-3.3-70B-Instruct",
        )
        return Settings(**{**values, **overrides})

    def test_selected_from_settings(self):
        from scee.ai.llm import SambaNovaProvider, build_provider

        provider = build_provider(self._settings())
        assert isinstance(provider, SambaNovaProvider)
        assert provider.model == "Meta-Llama-3.3-70B-Instruct"

    def test_missing_key_degrades_to_local(self):
        from scee.ai.llm import LocalExtractiveProvider, build_provider

        assert isinstance(build_provider(self._settings(llm_api_key="")), LocalExtractiveProvider)

    def test_request_and_response_shape(self, monkeypatch):
        import httpx

        from scee.ai.llm import build_provider

        captured = {}

        def fake_post(url, headers, json, timeout):
            captured.update(url=url, headers=headers, body=json)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": " Hello "}}],
                    "usage": {"completion_tokens": 2},
                },
                request=httpx.Request("POST", url),
            )

        monkeypatch.setattr(httpx, "post", fake_post)
        completion = build_provider(self._settings()).complete("sys", "q", "records")

        assert captured["url"] == "https://api.sambanova.ai/v1/chat/completions"
        assert captured["headers"]["Authorization"] == "Bearer test-key"
        assert captured["body"]["model"] == "Meta-Llama-3.3-70B-Instruct"
        assert captured["body"]["messages"][0] == {"role": "system", "content": "sys"}
        assert "records" in captured["body"]["messages"][1]["content"]
        assert completion.text == "Hello"
        assert completion.provider == "sambanova"
        assert completion.tokens_estimated == 2

    def test_failure_falls_back_to_local(self, monkeypatch):
        import httpx

        from scee.ai.llm import ResilientProvider, build_provider

        def fail(*args, **kwargs):
            raise httpx.ConnectError("down")

        monkeypatch.setattr(httpx, "post", fail)
        provider = ResilientProvider(build_provider(self._settings()))
        completion = provider.complete("sys", "robotics workshop", "The robotics workshop is on Friday.")
        assert completion.provider == "local"
        assert "robotics" in completion.text
