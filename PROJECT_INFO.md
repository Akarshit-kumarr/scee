# PROJECT INFO — Smart College Event Ecosystem (SCEE)

A single reference sheet for the project: what it is, what it does, how it is
built, and the exact commands to run it on localhost.

- **Project name:** Smart College Event Ecosystem (SCEE)
- **Institution:** Department of CSE, SET, Noida International University
- **Type:** AI- and analytics-based web platform covering the full college
  event lifecycle
- **Stack:** Python 3.12+ · FastAPI · SQLAlchemy 2 · Jinja2 · NumPy · SQLite
- **Runs with:** no cloud account, no API key, no GPU, no npm build step

---

## 1. Quick start — run on localhost

From inside the `scee/` project folder (the one holding `requirements.txt`):

```bash
python -m pip install -r requirements.txt     # 1. install dependencies
python -m scee.data.seed                      # 2. create + seed the database
python -m uvicorn scee.main:app --reload      # 3. start the server
```

Then open: **http://127.0.0.1:8000**

### Launcher scripts (shorter)

**Windows (PowerShell):**

```powershell
.\run.ps1 -Seed      # reset + reseed demo data, then start
.\run.ps1            # just start the server
.\run.ps1 -Test      # run the test suite instead
.\run.ps1 -Port 9000 # start on a different port
```

**Linux / macOS:**

```bash
./run.sh seed        # reset + reseed demo data
./run.sh             # start the server
./run.sh test        # run the test suite
PORT=9000 ./run.sh   # start on a different port
```

Both launchers create `.env` from `.env.example` on first run.

### Docker (optional)

```bash
docker compose up
```

Serves on http://127.0.0.1:8000 using the built-in adapters (SQLite,
in-process cache and bus).

### Useful URLs once running

| URL | What it shows |
|---|---|
| http://127.0.0.1:8000 | Landing page |
| http://127.0.0.1:8000/login | Sign-in |
| http://127.0.0.1:8000/dashboard | Student dashboard |
| http://127.0.0.1:8000/events | Event discovery |
| http://127.0.0.1:8000/organizer | Organiser console |
| http://127.0.0.1:8000/admin | Admin analytics |
| http://127.0.0.1:8000/verify | Public certificate verification |
| http://127.0.0.1:8000/architecture | Live subsystem status per layer |
| http://127.0.0.1:8000/docs | OpenAPI reference for all 52 endpoints |
| http://127.0.0.1:8000/health · `/ready` | Liveness / readiness probes |

### Demo sign-in — password `scee12345` for all three

| Role | Email | What it unlocks |
|---|---|---|
| Student | `student01@niu.edu.in` | Recommendations, registration, QR check-in, feedback, certificates |
| Organiser | `akarshit@niu.edu.in` | Event creation, live occupancy, forecasts, rosters, post-event reports |
| Administrator | `admin@niu.edu.in` | Campus KPIs, aspect rollups, model health, audit trail, roles |

---

## 2. What the project does

SCEE replaces scattered notice boards, WhatsApp groups and manual spreadsheets
with one instrumented pipeline. Five functional areas:

### Discovery and recommendation
A hybrid recommender blends four signals — collaborative (item-item
co-registration), content (TF-IDF cosine on event text against the student
interest profile), contextual (department, interest tags, time-to-event,
academic-year fit, paid-entry penalty, schedule clashes) and popularity.
Students with no history automatically shift weight onto content and context.
Results are diversity-capped at three per category and every recommendation
carries human-readable reasons.

### Registration and ticketing
Capacity-aware registration with waitlist queueing and automatic promotion when
a confirmed seat is cancelled, QR ticket issue, and notification fan-out over
the event bus.

### Evara — the AI assistant
Intent classification, retrieval over event records, FAQs, policies and venue
maps, grounded answer composition, confidence scoring, then escalation to a
human organiser when confidence is low. With the default `local` LLM provider,
answers are composed extractively from retrieved passages, so the assistant
cannot state a fact absent from college records.

### Attendance and crowd monitoring
QR check-in plus privacy-preserving crowd counting. The detector runs on the
venue edge device (`tools/edge_agent.py`): a frame is read, counted and
discarded in the same function, and only integers leave the process. Uploads
carry an HMAC signature because a device acts for a venue, not a person. The
server derives density bands and crowding alerts, and reconciles QR scans
against the vision peak — reporting the gap rather than trusting either number.

### Feedback, forecasting and reporting
Aspect-based sentiment over the five aspects from the synopsis (speaker, venue,
content, time management, organisation) with negation, intensifier and
contrastive-clause handling. Ridge-regularised regression forecasts attendance
from the completed events of this campus, blended with a category base rate,
and degrades to category rates or a documented prior when samples are thin.
Post-event reports assemble attendance, occupancy, sentiment, operations and
category benchmarks, then write the narrative from that assembled data only,
with recommendations prioritised high/medium/low and the triggering figure
quoted. Certificates carry an HMAC verification hash with a public verification
endpoint.

---

## 3. Architecture — five layers

| # | Layer | Package | Contents |
|---|---|---|---|
| 1 | Presentation | `scee/web` | 9 Jinja page shells + vanilla JS against the public REST API |
| 2 | API Gateway | `scee/gateway`, `scee/api` | JWT auth, RBAC, rate limiting, request context, `/api/v1` |
| 3 | Microservices | `scee/services`, `scee/ai` | 10 domain services + 6 AI modules over the event bus |
| 4 | Data Platform | `scee/data` | 13 tables, repositories, TTL cache, TF-IDF vector index |
| 5 | Infrastructure | `scee/infrastructure` | Logging, pub/sub bus, job scheduler, health probes |

Every managed service named in the synopsis (PostgreSQL, Redis, Kafka,
Pinecone, GPT-4o, YOLO, BERT) sits behind an adapter with a working local
default, switchable by environment variable with no application code change.

### REST surface — 52 endpoints under `/api/v1`

| Module | Endpoints | Area |
|---|---|---|
| `api/v1/analytics.py` | 22 | KPIs, funnels, occupancy, forecasts, reports, benchmarks |
| `api/v1/events.py` | 17 | Events, registration, waitlist, check-in, feedback, certificates |
| `api/v1/auth.py` | 8 | Sign-in/out, profile, roles, DPDPA export and erasure |
| `api/v1/ai.py` | 5 | Recommendations, Evara chat, languages, model health |

### Layout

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
├── run.sh · run.ps1         launchers
├── README.md                full engineering documentation
└── PROJECT_INFO.md          this file
```

---

## 4. Configuration

Copy `.env.example` to `.env` — everything has a working default, so the
project runs unmodified.

| Variable | Default (runs now) | Production target |
|---|---|---|
| `SCEE_DATABASE_URL` | `sqlite:///./scee.db` | `postgresql+psycopg://…` |
| `SCEE_CACHE_URL` | `memory://` | `redis://…` |
| `SCEE_BUS_URL` | `memory://` | `kafka://…` |
| `SCEE_VECTOR_BACKEND` | `local` (NumPy TF-IDF) | `pinecone` |
| `SCEE_LLM_PROVIDER` | `local` (extractive RAG) | `anthropic` / `openai` |
| `SCEE_HOST` · `SCEE_PORT` | `127.0.0.1` · `8000` | — |
| `SCEE_JWT_SECRET` | dev placeholder | **must be set in production** |
| `SCEE_EDGE_SHARED_SECRET` | dev placeholder | **must be set in production** |

Generate secrets with:

```bash
python -c "import secrets;print(secrets.token_urlsafe(48))"
```

`build_cache`, `build_bus`, `build_index` and `build_provider` select the
adapter and fall back to the local one when a dependency or service is
unavailable, so a missing Redis degrades rather than preventing boot.

---

## 5. Security and privacy

- PBKDF2-SHA256 passwords, 240 000 rounds, per-user salt, with transparent
  rehashing when the cost factor rises.
- HS256 JWT in an **HttpOnly** cookie, so page scripts never touch the token.
- Role hierarchy student → organiser → admin, enforced per route; organisers
  can only manage events they own.
- Sliding-window rate limiting, security headers, full audit log.
- Occupancy responses carry no personal identifier — asserted by test.
- Certificates carry an HMAC hash with a **public** verification endpoint, so a
  third party can confirm one without an account or database access.
- **DPDPA 2023 rights are implemented:** `GET /api/v1/auth/me/export` returns
  everything held about the user; `DELETE /api/v1/auth/me` anonymises the
  profile while preserving identity-free aggregate analytics.

---

## 6. Testing

```bash
python -m pytest        # 135 tests
```

55 unit tests (security primitives, vector store, sentiment, vision,
forecasting, cache, bus, rate limiter) in `tests/test_units.py` and 80
integration tests over the HTTP surface in `tests/test_api.py`.

The suite targets behaviour rather than coverage: forged, tampered and expired
JWTs are rejected distinctly; unknown email and wrong password return
byte-identical responses; waitlist promotion fills exactly the freed seats and
is idempotent; occupancy responses are asserted free of personal identifiers;
Evara must escalate on an incidental single-keyword match; the conversion
funnel is asserted monotonic.

---

## 7. Known limitations

The synopsis is a design document; this is a working single-node
implementation of it. Not claimed:

- **Impact targets are unvalidated.** +35–45% attendance and the rest are
  projections from the source report. This codebase makes them *measurable* —
  the funnel, engagement index and benchmarks are the instruments — but a real
  institutional pilot is what would test them.
- **Multilingual support is partial.** Six languages for greetings and
  escalation; retrieval and answers run in English. `translate_hook` is the
  seam for a translation provider.
- **Sentiment is lexicon-based**, not the fine-tuned BERT the synopsis
  specifies. `TransformerSentimentAnalyzer` has the identical interface and
  activates when `transformers` is installed.
- **Crowd counting runs simulated** unless `ultralytics` and a camera are
  present.
- **Single-node.** Microservice *boundaries* are real (separate modules, bus
  messaging, no cross-service table access) but they run in one process; the
  federated multi-campus architecture is not built.
- **Exam windows and holidays are hardcoded** placeholders in
  `EventService._exam_windows`. Real deployment reads these from the SIS.
- Demo seed data is synthetic and deterministic.

---

See `README.md` for the full engineering documentation, including measured
model metrics and the two defects the test suite uncovered.
