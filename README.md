# Smart College Event Ecosystem (SCEE)

A working implementation of the architecture described in the project synopsis:
an AI- and analytics-based platform covering the full college event lifecycle —
discovery, registration, intelligent assistance, attendance monitoring and
post-event evaluation.

It runs with **no cloud account, no API key, no GPU and no npm build step**.
Every managed service named in the synopsis (PostgreSQL, Redis, Kafka, Pinecone,
GPT-4o, YOLO, BERT) sits behind an adapter with a working local default, so the
system is functional today and switchable to the production stack by changing an
environment variable.

```
python -m pip install -r requirements.txt
python -m scee.data.seed
python -m uvicorn scee.main:app --reload
# open http://127.0.0.1:8000
```

Or use the launcher: `./run.sh seed && ./run.sh` (Linux/macOS) or
`.\run.ps1 -Seed` (Windows).

**Demo sign-in** — password `scee12345` for all three:

| Role | Email | What it unlocks |
|---|---|---|
| Student | `student01@niu.edu.in` | Recommendations, registration, QR check-in, feedback, certificates |
| Organiser | `akarshit@niu.edu.in` | Event creation, live occupancy, forecasts, rosters, post-event reports |
| Administrator | `admin@niu.edu.in` | Campus KPIs, aspect rollups, model health, audit trail, roles |

---

## The five layers

| # | Layer | Package | Contents |
|---|---|---|---|
| 1 | Presentation | `scee/web` | Jinja page shells + vanilla JS against the public REST API |
| 2 | API Gateway | `scee/gateway`, `scee/api` | JWT auth, RBAC, rate limiting, request context, `/api/v1` |
| 3 | Microservices | `scee/services`, `scee/ai` | 10 services + 6 AI modules, communicating over the event bus |
| 4 | Data Platform | `scee/data` | 13 tables, repositories, TTL cache, TF-IDF vector index |
| 5 | Infrastructure | `scee/infrastructure` | Logging, pub/sub bus, job scheduler, health probes |

`/architecture` renders this with live subsystem status. `/docs` is the generated
OpenAPI reference for all 52 endpoints.

---

## What the AI modules actually do

### Hybrid recommendation engine — `scee/ai/recommender.py`
Blends four signals with normalised weights:

- **Collaborative** — cosine-normalised item-item co-registration ("students with
  similar registrations also attended this"), averaged over the three strongest
  neighbours so one coincidence cannot dominate.
- **Content** — TF-IDF cosine between the student's interest/history profile and
  event text.
- **Contextual** — department match, interest-tag overlap, time-to-event,
  academic-year fit, paid-entry penalty, and a penalty for clashing with an
  event the student already joined.
- **Popularity** — normalised registration count.

A student with no history automatically shifts weight onto content and context
(the synopsis's content-based fallback). Results are diversity-capped at three
per category, and every recommendation carries human-readable `reasons`.

Cold-start behaviour, measured on the seeded campus: a profile of
`robotics, iot` in ECE ranks *Robotics Build Workshop* first at **0.93** with
content similarity 1.00.

### Evara — RAG assistant — `scee/ai/evara.py`
Intent classification → retrieval over event records, FAQs, policies and venue
maps → grounded answer composition → confidence scoring → escalation.

Two calibration decisions worth knowing about, both derived from measurement on
this corpus rather than guessed:

- **`CONFIDENCE_SCALE`** — raw composite scores for answerable questions land in
  0.23–0.55, so they are divided by 0.45 to produce an interpretable 0–1
  confidence.
- **`MIN_QUERY_COVERAGE`** — the best-matching passage must contain at least a
  third of the question's content words. Cosine similarity alone rated
  *"who won the 1998 football world cup"* at full confidence because it matched
  a Football Tournament record on the single word "football". Coverage rejects
  that class of false positive; genuine questions cover half their terms or more.

Measured on a 12-query matrix (8 answerable, 4 out-of-scope): **12/12** correct
answer-or-escalate decisions.

With `SCEE_LLM_PROVIDER=local` (the default) answers are composed extractively
from retrieved passages, so the assistant **cannot state a fact absent from
college records**. Set `anthropic`, `openai` or `sambanova` with a key for generative
phrasing.

### Aspect-based sentiment — `scee/ai/sentiment.py`
Scores feedback across the five aspects from the synopsis — speaker, venue,
content, time management, organisation — with negation ("not great"),
intensifiers ("extremely"), and contrastive-clause handling so
*"content was good **but** the organisation was disorganised"* does not leak the
positive term into the organisation bucket.

It is a lexicon-and-rules model, not BERT. That is a deliberate trade:
microsecond latency and zero model download, weaker on sarcasm and
out-of-vocabulary idiom. `TransformerSentimentAnalyzer` has the identical
interface and activates when `transformers` is installed — the aspect taxonomy
and all downstream analytics are unchanged.

### Crowd counting — `scee/ai/vision.py`
The privacy model from the synopsis, implemented literally rather than promised:

- The detector runs **on the venue edge device**. A frame is read, counted and
  discarded in the same function; only integers leave the process.
- Uploads carry an **HMAC signature** over the payload, because a device acts on
  behalf of a venue rather than a person — it holds no user token.
- The ingest endpoint accepts aggregate counts only. A test asserts that no
  occupancy response contains `user_id` or `email` anywhere in its JSON.

`SimulatedCrowdCounter` generates a deterministic arrival curve (pre-event ramp,
plateau, decay) so the whole pipeline is demonstrable without hardware.
`tools/edge_agent.py` is the real device program; run it with `--camera 0` for
YOLO or without for simulation.

Server-side, `OccupancyAnalyzer` derives density bands, crowding alerts, and
**reconciles QR scans against the vision peak** — reporting the gap rather than
silently trusting either number.

### Predictive analytics — `scee/ai/forecasting.py`
Ridge-regularised linear regression on this campus's own completed events
(features: registrations, capacity, paid, weekend, hour, lead time), blended
65/35 with a category base rate to keep it honest. Below 8 samples it falls back
to category rates, and with no history at all to a documented prior — reporting
low confidence instead of a confident guess. On the seeded data it fits
**R² = 0.81**.

Also: no-show rates, waitlist sizing, resource plans (seating, catering,
volunteers, AV, washrooms with stated ratios), budget break-even, calendar
conflict detection (venue clashes, exam windows, holidays, class hours) with
clash-free slot suggestions, and a composite engagement index.

### Post-event intelligence — `scee/services/reports.py`
Assembles attendance, occupancy, aspect sentiment, operations and
category benchmarks, then writes the narrative **from that assembled data only**.
Recommendations are prioritised high/medium/low with the triggering figure
quoted. The scheduler generates these automatically for completed events.

---

## Testing

```
python -m pytest            # 135 tests
```

55 unit tests (security primitives, vector store, sentiment, vision,
forecasting, cache, bus, rate limiter) and 80 integration tests over the HTTP
surface.

The suite is written to catch behaviour, not to decorate coverage. Examples:

- Forged, tampered and expired JWTs are each rejected distinctly.
- Unknown email and wrong password return byte-identical responses.
- Waitlist promotion fills exactly the freed seats, renumbers the queue, and is
  idempotent.
- An occupancy response is asserted to contain no personal identifier.
- Evara must escalate on an incidental single-keyword match.
- The conversion funnel is asserted monotonic.

### Two defects the tests found

Recorded because both are the kind that survive code review:

**A non-terminating loop in waitlist promotion.** The session factory runs with
`autoflush=False`. `promote_waitlist` set `status = confirmed` in Python and then
re-queried `confirmed_count()` on the next loop iteration — but the pending
`UPDATE` had never reached the database, so the count never moved and the same
row was promoted forever. The request hung and published an unbounded stream of
notifications. It only triggered when a *confirmed* seat was cancelled on an
event that *had* a waitlist, which is why earlier manual testing missed it. Fixed
by computing the free-seat count and the promotion set once, up front; the
`TestWaitlistPromotion` class pins the termination and the arithmetic.

**Peak occupancy measured per zone instead of per instant.** A multi-zone venue
writes one row per zone per timestamp, and the peak was `max(head_count)` — the
busiest single zone. A 36-person event in a three-zone theatre reported a peak of
13, which made scan-vs-vision reconciliation claim a 75% discrepancy. Now summed
by timestamp: peak 37 against 36 scanned, "agree within 10%".

---

## Configuration

Copy `.env.example` to `.env`. Everything has a working default.

| Variable | Default (runs now) | Synopsis target |
|---|---|---|
| `SCEE_DATABASE_URL` | SQLite | `postgresql+psycopg://…` |
| `SCEE_CACHE_URL` | `memory://` | `redis://…` |
| `SCEE_BUS_URL` | `memory://` | `kafka://…` |
| `SCEE_VECTOR_BACKEND` | `local` (numpy TF-IDF) | `pinecone` |
| `SCEE_LLM_PROVIDER` | `local` (extractive) | `anthropic` / `openai` / `sambanova` |
| `SCEE_JWT_SECRET` | dev placeholder | **must be set in production** |
| `SCEE_EDGE_SHARED_SECRET` | dev placeholder | **must be set in production** |

Generate secrets with `python -c "import secrets;print(secrets.token_urlsafe(48))"`.

Swapping a backend requires no application code change — `build_cache`,
`build_bus`, `build_index` and `build_provider` select the adapter and fall back
to the local one if the dependency or service is unavailable, so a missing Redis
degrades rather than preventing boot.

---

## Security and privacy

- PBKDF2-SHA256 passwords, 240 000 rounds, per-user salt, with transparent
  rehashing when the cost factor rises.
- HS256 JWT in an **HttpOnly** cookie, so page scripts never touch the token.
- Role hierarchy student → organiser → admin, enforced per route; organisers can
  only manage events they own.
- Sliding-window rate limiting, security headers, full audit log.
- Certificates carry an HMAC verification hash and a **public** verification
  endpoint, so a third party can confirm one without an account or database access.
- **DPDPA 2023 rights are implemented, not just documented**: `GET
  /api/v1/auth/me/export` returns everything held about the user; `DELETE
  /api/v1/auth/me` anonymises the profile while preserving aggregate analytics
  that carry no identity.

---

## Honest limitations

The synopsis is a design document; this is a working single-node
implementation of it. What is **not** claimed:

- **The impact targets are unvalidated.** +35–45% attendance, −30–40% planning
  time and the rest are projections from the source report. This codebase makes
  them *measurable* — the funnel, engagement index and benchmarks are the
  instruments — but a real institutional pilot is what would test them.
- **Multilingual support is partial.** Six languages are declared for greetings
  and escalation; retrieval and answers run in English. `translate_hook` is the
  seam for a translation provider. `GET /api/v1/chat/languages` states this.
- **Sentiment is lexicon-based**, not the fine-tuned BERT the synopsis specifies.
- **Crowd counting runs simulated** unless `ultralytics` and a camera are present.
- **Single-node.** Microservice *boundaries* are real (separate modules, bus
  messaging, no cross-service table access) but they run in one process; the
  federated multi-campus architecture is not built.
- **Exam windows and holidays are hardcoded** placeholders in
  `EventService._exam_windows`. Real deployment reads these from the SIS.
- Demo seed data is synthetic and deterministic.

---

## Layout

```
scee/
├── scee/
│   ├── main.py              application factory, wires all five layers
│   ├── config.py            environment-resolved settings
│   ├── infrastructure/      logging, cache, event bus, scheduler
│   ├── data/                models, repositories, schemas, vector index, seed
│   ├── gateway/             security primitives, dependencies, middleware
│   ├── services/            10 domain services
│   ├── ai/                  recommender, evara, sentiment, vision, forecasting, llm
│   ├── api/v1/              52 REST endpoints
│   └── web/                 templates + static assets
├── tests/                   135 tests
├── tools/edge_agent.py      venue edge device program
├── Dockerfile · docker-compose.yml · .github/workflows/ci.yml
└── run.sh · run.ps1
```

---

Built from the Smart College Event Ecosystem synopsis — Department of CSE, SET,
Noida International University.
