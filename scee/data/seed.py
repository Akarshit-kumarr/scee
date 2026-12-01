"""Demo dataset.

Builds a believable campus year: past events with attendance, feedback and
occupancy curves (so the analytics and reports have something real to chew on),
events running right now, and upcoming events to recommend and forecast.

Deterministic - seeded RNG - so every run produces the same campus.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Optional

from ..ai.sentiment import LexiconSentimentAnalyzer
from ..ai.vision import SimulatedCrowdCounter, sample_times
from ..gateway.security import (
    certificate_hash,
    certificate_serial,
    hash_password,
    new_qr_token,
)
from ..infrastructure.logging import get_logger
from .db import session_scope, utcnow
from .models import (
    EVENT_COMPLETED,
    EVENT_PUBLISHED,
    REG_CONFIRMED,
    REG_WAITLISTED,
    Base,
    ROLE_ADMIN,
    ROLE_ORGANIZER,
    ROLE_STUDENT,
)
from .repositories import Repositories

log = get_logger("scee.seed")

DEMO_PASSWORD = "scee12345"

DEPARTMENTS = ["CSE", "ECE", "Mechanical", "Management", "Biotechnology", "Civil"]

INTEREST_POOL = [
    "ai", "machine learning", "web development", "robotics", "cybersecurity",
    "data science", "entrepreneurship", "music", "dance", "drama", "photography",
    "football", "cricket", "athletics", "debate", "literature", "finance",
    "design", "cloud", "iot",
]

VENUES = [
    ("Main Auditorium", "Academic Block A", 500, ["front", "middle", "rear"], True),
    ("Seminar Hall 1", "Academic Block B", 120, ["main"], True),
    ("Seminar Hall 2", "Academic Block B", 120, ["main"], False),
    ("Open Air Theatre", "Central Lawn", 1200, ["stage-left", "stage-right", "gallery"], True),
    ("CSE Lab Complex", "Academic Block C", 80, ["lab-1", "lab-2"], True),
    ("Sports Ground", "Sports Complex", 2000, ["north-stand", "south-stand"], False),
    ("Innovation Studio", "Incubation Centre", 60, ["main"], True),
]

EVENT_TEMPLATES = [
    ("AI & Machine Learning Bootcamp", "technical", ["ai", "machine learning", "python"],
     "CSE", "Dr. Meera Raghavan",
     "A hands-on bootcamp covering supervised learning, model evaluation and a "
     "deployment walkthrough. Participants build and ship a working classifier."),
    ("Smart India Hackathon Internal Round", "technical",
     ["hackathon", "coding", "innovation"], "CSE", "Industry panel",
     "Twenty-four hour internal qualifier for the national hackathon. Teams of four "
     "build a working prototype against problem statements from partner organisations."),
    ("Cybersecurity Capture The Flag", "technical", ["cybersecurity", "ctf"], "CSE",
     "Rohan Dasgupta",
     "Jeopardy-style CTF with web, forensics and cryptography tracks. Laptops required."),
    ("Annual Cultural Fest - Rangmanch", "cultural", ["music", "dance", "drama"], None,
     "Student Council",
     "The flagship two-day cultural festival with dance, music, drama and fashion "
     "showcases from every department."),
    ("Battle of Bands", "cultural", ["music", "performance"], None, "Music Club",
     "Inter-department band competition judged on originality, stage presence and "
     "technical skill."),
    ("Inter-Department Football Tournament", "sports", ["football", "tournament"], None,
     "Sports Committee",
     "Knockout football tournament across all departments, played over two weekends."),
    ("Athletics Meet", "sports", ["athletics", "track"], None, "Sports Committee",
     "Track and field events including sprints, relays, long jump and shot put."),
    ("Research Paper Writing Workshop", "academic", ["research", "writing"], "CSE",
     "Dr. S. Venkatesh",
     "Structuring a paper, literature review strategy, plagiarism norms and how to "
     "select a target venue for publication."),
    ("Industry Connect: Careers in Cloud", "academic", ["cloud", "careers"], "CSE",
     "Priya Nair, Cloud Architect",
     "A practitioner session on cloud career paths, certifications that matter and "
     "what hiring panels actually look for."),
    ("Entrepreneurship Summit", "academic", ["entrepreneurship", "startup", "finance"],
     "Management", "Founders panel",
     "Founders and investors discuss idea validation, early fundraising and the "
     "realities of building a company from a campus."),
    ("Robotics Build Workshop", "workshop", ["robotics", "iot", "hardware"], "ECE",
     "Prof. A. Khan",
     "Build a line-following robot from scratch. Covers sensor calibration, motor "
     "drivers and embedded control loops."),
    ("Design Thinking Sprint", "workshop", ["design", "innovation"], "Management",
     "Ananya Bose",
     "A one-day sprint through empathy mapping, problem framing, rapid prototyping "
     "and user testing."),
    ("IoT and Edge Computing Lab", "workshop", ["iot", "cloud", "edge"], "ECE",
     "Dr. K. Subramanian",
     "Deploy a sensor network, process data at the edge and stream aggregates to a "
     "dashboard."),
    ("Photography Walk and Exhibition", "cultural", ["photography", "art"], None,
     "Photography Club",
     "A guided campus photo walk followed by a curated print exhibition of the best "
     "submissions."),
    ("Inter-College Debate Championship", "academic", ["debate", "literature"],
     "Management", "Literary Society",
     "British parliamentary format debate with teams from twelve colleges."),
]

POSITIVE_COMMENTS = [
    "The speaker was extremely knowledgeable and the content was very practical.",
    "Excellent session. Well organised and the hands-on part was genuinely useful.",
    "Loved the interactive format. The examples were relevant and clear.",
    "Great event, very informative. The venue was comfortable and sound was good.",
    "Outstanding organisation and punctual start. Volunteers were friendly and helpful.",
    "Really enjoyed it. Content was insightful and the speaker answered every question.",
    "One of the best workshops this semester. Practical, engaging and worth the time.",
]

MIXED_COMMENTS = [
    "Content was good but the hall was crowded and seating was uncomfortable.",
    "Useful session, however it started late and overran by almost an hour.",
    "The speaker was good though the slides were a bit confusing in places.",
    "Interesting topic but the audio was poor at the rear of the auditorium.",
    "Well organised, although the registration queue was very long.",
    "Decent content. Time management could be better - the breaks were rushed.",
]

NEGATIVE_COMMENTS = [
    "Disorganised and confusing. The session started 45 minutes late and the AC was not working.",
    "Disappointing. The content was shallow and irrelevant to what was advertised.",
    "Poor arrangements - no water, crowded hall and volunteers were unresponsive.",
    "Waste of time. The projector failed and nobody fixed it for half the session.",
    "The speaker was unprepared and the material was repetitive.",
]

NEUTRAL_COMMENTS = [
    "It was okay. Nothing remarkable either way.",
    "Average session. Some parts were useful.",
    "Fine overall. Attended for the certificate.",
    "",
]

KNOWLEDGE_DOCS = [
    ("How do I register for an event?", "faq",
     "Open the event page from Discover Events and click Register. If the event is full "
     "you are placed on the waitlist automatically and promoted in order when a seat "
     "frees up. You receive an in-app notification either way. Registration closes when "
     "the event starts."),
    ("How does check-in work?", "faq",
     "Every confirmed registration generates a unique QR code shown on your My Events "
     "page. Show it at the venue entrance and the organiser scans it. If scanning fails, "
     "the organiser can check you in manually. Check-in opens on the day of the event "
     "and closes at the end of that day."),
    ("When do I get my certificate?", "faq",
     "Participation certificates are issued only after verified attendance - you must be "
     "checked in. Once the event is marked completed, the certificate appears under My "
     "Certificates with a unique serial number. Anyone can verify that serial through "
     "the public verification endpoint."),
    ("Can I cancel my registration?", "faq",
     "Yes. Open the event and choose Cancel Registration any time before you check in. "
     "Your seat is released immediately and the first student on the waitlist is "
     "promoted. You cannot cancel after checking in."),
    ("What are the event fees and refund rules?", "policy",
     "Most campus events are free. Paid events show the fee on the event page before you "
     "register. Fees are refundable up to 48 hours before the event start time. "
     "Cancellations inside 48 hours are not refunded, except when the organiser cancels "
     "the event, in which case the full fee is returned."),
    ("Attendance and eligibility policy", "policy",
     "Students must hold a confirmed registration to check in; waitlisted students must "
     "be promoted first. Attendance at an event counts toward co-curricular credit only "
     "when the check-in is verified. A student who registers and repeatedly does not "
     "attend may be deprioritised for capacity-limited events."),
    ("Privacy and data protection", "policy",
     "SCEE collects only what it needs to run events: your profile, registrations, "
     "attendance and feedback. Venue cameras are processed on local edge devices and only "
     "anonymous head counts are transmitted - no video or image ever leaves the venue and "
     "no identity is attached to an occupancy reading. You can export or delete your data "
     "from your profile page at any time. This follows the Digital Personal Data "
     "Protection Act, 2023."),
    ("Venue map and directions", "venue_map",
     "Main Auditorium is on the ground floor of Academic Block A, directly opposite the "
     "main gate. Seminar Halls 1 and 2 are on the second floor of Academic Block B. The "
     "CSE Lab Complex is in Academic Block C, third floor. The Open Air Theatre is on the "
     "Central Lawn behind the library. The Sports Ground and Sports Complex are at the "
     "north end of campus. Visitor parking is beside Academic Block A."),
    ("Who do I contact about an event?", "faq",
     "Each event page lists the organiser. For anything the assistant cannot answer, ask "
     "to be connected to an event coordinator and your question is escalated to the "
     "organising team with your query attached."),
    ("Accessibility support", "policy",
     "All ground-floor venues are wheelchair accessible. Request accessibility support, "
     "a sign-language interpreter or reserved front-row seating by contacting the event "
     "organiser at least 48 hours in advance."),
]


def seed(
    *,
    students: int = 70,
    reset: bool = False,
    now: Optional[datetime] = None,
    rng_seed: int = 20261104,
) -> dict:
    """Populate the database. Returns a summary of what was created."""
    from .db import get_engine

    engine = get_engine()
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    rng = random.Random(rng_seed)
    analyzer = LexiconSentimentAnalyzer()
    now = now or utcnow()
    summary: dict = {}

    with session_scope() as session:
        repos = Repositories(session)

        if repos.users.count() > 0 and not reset:
            log.info("database already seeded; skipping")
            return {"skipped": True, "users": repos.users.count(),
                    "events": repos.events.count()}

        # -- venues --------------------------------------------------------- #
        venues = [
            repos.venues.create(
                name=name, building=building, capacity=capacity, zones=zones,
                has_edge_device=has_edge,
            )
            for name, building, capacity, zones, has_edge in VENUES
        ]

        # -- knowledge base ------------------------------------------------- #
        for title, doc_type, body in KNOWLEDGE_DOCS:
            repos.knowledge.create(title=title, body=body, doc_type=doc_type)

        # -- people --------------------------------------------------------- #
        password_hash = hash_password(DEMO_PASSWORD)

        admin = repos.users.create(
            name="Sonam Bhati", email="admin@niu.edu.in", password_hash=password_hash,
            role=ROLE_ADMIN, department="CSE", interests=["ai", "data science"],
            mfa_enabled=True,
        )

        organizers = [
            repos.users.create(
                name=name, email=email, password_hash=password_hash, role=ROLE_ORGANIZER,
                department=department, interests=interests,
            )
            for name, email, department, interests in [
                ("Akarshit Kumar", "akarshit@niu.edu.in", "CSE", ["ai", "cloud"]),
                ("Anshul Sharma", "anshul@niu.edu.in", "CSE", ["cybersecurity", "web development"]),
                ("Abhishek Kumar", "abhishek@niu.edu.in", "ECE", ["robotics", "iot"]),
                ("Anjali Singh", "anjali@niu.edu.in", "Management", ["entrepreneurship", "debate"]),
                ("Cultural Secretary", "culture@niu.edu.in", None, ["music", "dance", "drama"]),
                ("Sports Secretary", "sports@niu.edu.in", None, ["football", "athletics"]),
            ]
        ]

        student_users = []
        for index in range(students):
            department = DEPARTMENTS[index % len(DEPARTMENTS)]
            interests = rng.sample(INTEREST_POOL, k=rng.randint(2, 5))
            student_users.append(
                repos.users.create(
                    name=f"Student {index + 1:02d}",
                    email=f"student{index + 1:02d}@niu.edu.in",
                    password_hash=password_hash,
                    role=ROLE_STUDENT,
                    department=department,
                    year=1 + (index % 4),
                    registration_no=f"NIU-23-{4000 + index}",
                    interests=interests,
                    language="en",
                )
            )
        session.flush()

        # -- events --------------------------------------------------------- #
        # 18 past, 2 live, 10 upcoming.
        created_events = []
        schedule: list[tuple[int, str]] = (
            [(-days, "past") for days in range(84, 3, -5)][:18]
            + [(0, "live"), (0, "live")]
            + [(days, "upcoming") for days in (1, 2, 4, 6, 9, 12, 16, 21, 28, 35)]
        )

        for position, (day_offset, phase) in enumerate(schedule):
            template = EVENT_TEMPLATES[position % len(EVENT_TEMPLATES)]
            title, category, tags, department, speaker, description = template
            venue = venues[position % len(venues)]

            if phase == "live":
                # Started 40 minutes ago, runs for another 80.
                starts_at = now - timedelta(minutes=40)
                ends_at = now + timedelta(minutes=80)
            else:
                hour = rng.choice([10, 11, 14, 16, 17, 18])
                base = (now + timedelta(days=day_offset)).replace(
                    hour=hour, minute=0, second=0, microsecond=0
                )
                starts_at = base
                ends_at = base + timedelta(hours=rng.choice([2, 2, 3, 4]))

            # Every fifth event is deliberately small so the waitlist path is
            # exercised by the demo data.
            if position % 5 == 4:
                capacity = min(venue.capacity, rng.choice([18, 22, 25]))
            else:
                capacity = min(venue.capacity, rng.choice([60, 80, 100, 120, 150, 200, 300]))
            is_paid = category in {"cultural", "workshop"} and rng.random() < 0.35
            edition = f" {starts_at:%b %Y}" if position >= len(EVENT_TEMPLATES) else ""

            event = repos.events.create(
                title=f"{title}{edition}",
                description=description,
                category=category,
                tags=tags,
                department=department,
                speaker=speaker,
                event_format="in-person",
                organizer_id=rng.choice(organizers).id,
                venue_id=venue.id,
                starts_at=starts_at,
                ends_at=ends_at,
                capacity=capacity,
                is_paid=is_paid,
                price=float(rng.choice([100, 150, 200, 250])) if is_paid else 0.0,
                status=EVENT_COMPLETED if phase == "past" else EVENT_PUBLISHED,
                issues_certificate=category != "sports",
                created_at=starts_at - timedelta(days=rng.randint(7, 30)),
            )
            created_events.append((event, phase))
        session.flush()

        # -- registrations, attendance, feedback, occupancy ----------------- #
        counts = {"registrations": 0, "waitlisted": 0, "attendance": 0,
                  "feedback": 0, "occupancy": 0, "certificates": 0}

        # Participation propensity per student: a few are very active, most
        # attend a handful of events. Without this every student registers for
        # nearly every event and the recommender has no candidates left.
        propensity = {s.id: rng.betavariate(2, 5) for s in student_users}

        for event, phase in created_events:
            # Interest-weighted demand: students whose interests match the event
            # tags are much more likely to register.
            tag_set = set(event.tags or [])

            def appeal(student) -> float:
                score = propensity[student.id]
                if tag_set & set(student.interests or []):
                    score += 0.55
                if student.department == event.department:
                    score += 0.30
                return score * rng.uniform(0.6, 1.4)

            # Demand can exceed capacity (that is what creates a waitlist), but
            # no single event pulls in more than ~55% of the student body.
            target = min(
                int(len(student_users) * 0.55),
                max(5, int(event.capacity * rng.uniform(0.55, 1.35))),
            )
            chosen = sorted(student_users, key=appeal, reverse=True)[:target]

            confirmed_count = 0
            waitlist_position = 0
            for student in chosen:
                if confirmed_count < event.capacity:
                    status_value, position = REG_CONFIRMED, None
                    confirmed_count += 1
                else:
                    waitlist_position += 1
                    status_value, position = REG_WAITLISTED, waitlist_position
                    counts["waitlisted"] += 1

                repos.registrations.create(
                    event_id=event.id, user_id=student.id, status=status_value,
                    waitlist_position=position, source=rng.choice(["web", "web", "mobile"]),
                    qr_token=new_qr_token(),
                    created_at=event.created_at + timedelta(
                        hours=rng.randint(1, max(2, (event.starts_at - event.created_at).days * 24))
                    ),
                )
                counts["registrations"] += 1

            if phase == "upcoming":
                continue

            # Attendance: category-dependent show-up rate.
            show_rate = {
                "technical": 0.78, "workshop": 0.80, "academic": 0.68,
                "cultural": 0.72, "sports": 0.64,
            }.get(event.category, 0.70)
            if event.is_paid:
                show_rate = min(0.93, show_rate + 0.12)
            if phase == "live":
                show_rate *= 0.75  # still filling up

            confirmed = repos.registrations.for_event(event.id, status=REG_CONFIRMED)
            attendees = []
            for registration in confirmed:
                if rng.random() < show_rate:
                    checked_in_at = event.starts_at + timedelta(
                        minutes=int(abs(rng.gauss(8, 14)))
                    )
                    if checked_in_at > event.ends_at:
                        checked_in_at = event.ends_at - timedelta(minutes=5)
                    repos.attendance.create(
                        event_id=event.id, user_id=registration.user_id,
                        method=rng.choices(["qr", "manual"], weights=[9, 1])[0],
                        checked_in_at=checked_in_at,
                    )
                    attendees.append(registration.user_id)
                    counts["attendance"] += 1

            # Occupancy curve from the simulated edge device.
            venue_zones = next(
                (v.zones for v in venues if v.id == event.venue_id), ["main"]
            ) or ["main"]
            counter = SimulatedCrowdCounter(
                expected_peak=max(len(attendees), 1), zones=venue_zones
            )
            horizon = min(now, event.ends_at)
            for timestamp in sample_times(event.starts_at, horizon, every_minutes=10):
                for zone in venue_zones:
                    reading = counter.count(
                        event_id=event.id, starts_at=event.starts_at, ends_at=event.ends_at,
                        now=timestamp, zone=zone, device_id="simulator",
                    )
                    area = max(event.capacity, 1) * 1.2
                    repos.occupancy.create(
                        venue_id=event.venue_id, event_id=event.id, zone=zone,
                        head_count=reading.head_count,
                        density=round(reading.head_count / area, 3),
                        entries=reading.entries, exits=reading.exits,
                        device_id="simulator", recorded_at=timestamp,
                    )
                    counts["occupancy"] += 1

            if phase != "past":
                continue

            # Feedback from roughly 45% of attendees, with an event-level mood.
            mood = rng.random()
            for user_id in attendees:
                if rng.random() > 0.45:
                    continue
                roll = rng.random()
                if mood > 0.75:
                    pool, rating = POSITIVE_COMMENTS, rng.choice([5, 5, 4])
                elif mood < 0.22:
                    if roll < 0.55:
                        pool, rating = NEGATIVE_COMMENTS, rng.choice([1, 2, 2])
                    else:
                        pool, rating = MIXED_COMMENTS, rng.choice([2, 3])
                else:
                    if roll < 0.55:
                        pool, rating = POSITIVE_COMMENTS, rng.choice([4, 5])
                    elif roll < 0.85:
                        pool, rating = MIXED_COMMENTS, rng.choice([3, 4])
                    else:
                        pool, rating = NEUTRAL_COMMENTS, 3

                comment = rng.choice(pool)
                result = analyzer.analyze(comment, rating)
                repos.feedback.create(
                    event_id=event.id, user_id=user_id, rating=rating, comment=comment,
                    sentiment_label=result.label, sentiment_score=result.score,
                    aspects=result.aspects_as_dict(),
                    created_at=event.ends_at + timedelta(hours=rng.randint(1, 48)),
                )
                counts["feedback"] += 1

            # Certificates for verified attendance.
            if event.issues_certificate:
                from ..config import get_settings

                secret = get_settings().jwt_secret
                for user_id in attendees:
                    serial = certificate_serial(event.id, user_id)
                    repos.certificates.create(
                        event_id=event.id, user_id=user_id, serial=serial,
                        verification_hash=certificate_hash(serial, secret),
                        issued_at=event.ends_at + timedelta(hours=2),
                    )
                    counts["certificates"] += 1

        # -- a few notifications so the tray is not empty ------------------- #
        for student in student_users[:12]:
            repos.notifications.create(
                user_id=student.id, channel="in-app", title="Welcome to SCEE",
                body="Discover events, get personalised recommendations and ask Evara "
                     "anything about campus events.",
            )

        repos.audit.log("system.seeded", actor_id=admin.id, entity="system",
                        meta={"students": students})

        summary = {
            "venues": len(venues),
            "knowledge_docs": len(KNOWLEDGE_DOCS),
            "users": repos.users.count(),
            "events": repos.events.count(),
            **counts,
            "login": {
                "admin": "admin@niu.edu.in",
                "organizer": "akarshit@niu.edu.in",
                "student": "student01@niu.edu.in",
                "password": DEMO_PASSWORD,
            },
        }

    log.info("seed complete: %s", {k: v for k, v in summary.items() if k != "login"})
    return summary


if __name__ == "__main__":  # pragma: no cover
    import json

    from ..infrastructure.logging import configure_logging

    configure_logging()
    print(json.dumps(seed(reset=True), indent=2, default=str))
