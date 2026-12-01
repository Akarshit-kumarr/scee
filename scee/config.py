"""Configuration for every layer, resolved from the environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (avoids a dependency on python-dotenv)."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # Layer 5 - infrastructure
    env: str = field(default_factory=lambda: _env("SCEE_ENV", "development"))
    host: str = field(default_factory=lambda: _env("SCEE_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("SCEE_PORT", 8000))
    log_level: str = field(default_factory=lambda: _env("SCEE_LOG_LEVEL", "INFO"))

    # Layer 4 - data platform
    database_url: str = field(
        default_factory=lambda: _env("SCEE_DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'scee.db'}")
    )
    cache_url: str = field(default_factory=lambda: _env("SCEE_CACHE_URL", "memory://"))
    bus_url: str = field(default_factory=lambda: _env("SCEE_BUS_URL", "memory://"))
    vector_backend: str = field(default_factory=lambda: _env("SCEE_VECTOR_BACKEND", "local"))

    # Layer 2 - API gateway
    jwt_secret: str = field(default_factory=lambda: _env("SCEE_JWT_SECRET", "dev-only-insecure-secret"))
    jwt_ttl_minutes: int = field(default_factory=lambda: _env_int("SCEE_JWT_TTL_MINUTES", 720))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("SCEE_RATE_LIMIT_PER_MINUTE", 240))

    # AI modules
    llm_provider: str = field(default_factory=lambda: _env("SCEE_LLM_PROVIDER", "local"))
    llm_model: str = field(default_factory=lambda: _env("SCEE_LLM_MODEL", "claude-sonnet-5"))
    llm_api_key: str = field(default_factory=lambda: _env("SCEE_LLM_API_KEY", ""))
    edge_shared_secret: str = field(
        default_factory=lambda: _env("SCEE_EDGE_SHARED_SECRET", "edge-device-secret")
    )

    api_prefix: str = "/api/v1"

    @property
    def is_production(self) -> bool:
        return self.env.lower() in {"production", "prod"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")
    return Settings()
