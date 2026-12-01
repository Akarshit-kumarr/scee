"""Test fixtures.

Each test run gets its own temporary SQLite file and a fresh app, so tests
never touch the development database and never share model state.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Environment must be set before scee.config caches its settings.
_TMP = Path(tempfile.mkdtemp(prefix="scee-tests-"))
os.environ["SCEE_DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["SCEE_JWT_SECRET"] = "test-secret-not-for-production"
os.environ["SCEE_ENV"] = "test"
os.environ["SCEE_LOG_LEVEL"] = "WARNING"
os.environ["SCEE_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["SCEE_EDGE_SHARED_SECRET"] = "test-edge-secret"
os.environ["SCEE_LLM_PROVIDER"] = "local"

from fastapi.testclient import TestClient  # noqa: E402

from scee.config import get_settings  # noqa: E402
from scee.data.db import get_engine, session_scope  # noqa: E402
from scee.data.models import Base  # noqa: E402
from scee.data.repositories import Repositories  # noqa: E402
from scee.data.seed import DEMO_PASSWORD, seed  # noqa: E402
from scee.main import create_app  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def seeded(settings):
    """One seeded database for the whole session - seeding is the slow part."""
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    summary = seed(students=24, reset=True)
    yield summary


@pytest.fixture(scope="session")
def app(seeded, settings):
    application = create_app(settings)
    with TestClient(application) as client:
        yield application, client


@pytest.fixture()
def client(app):
    _, test_client = app
    return test_client


@pytest.fixture()
def repos():
    with session_scope() as session:
        yield Repositories(session)


def _sign_in(client: TestClient, email: str) -> dict:
    response = client.post(
        "/api/v1/auth/login", json={"email": email, "password": DEMO_PASSWORD}
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture()
def student_token(client):
    return _sign_in(client, "student01@niu.edu.in")


@pytest.fixture()
def student_headers(student_token):
    return {"Authorization": f"Bearer {student_token['access_token']}"}


@pytest.fixture()
def organizer_headers(client):
    token = _sign_in(client, "akarshit@niu.edu.in")
    return {"Authorization": f"Bearer {token['access_token']}"}


@pytest.fixture()
def admin_headers(client):
    token = _sign_in(client, "admin@niu.edu.in")
    return {"Authorization": f"Bearer {token['access_token']}"}
