"""Runtime configuration, read from environment variables.

Demo API keys are defaults for local use only. Override them via the
environment (see ``.env.example``) before exposing the service anywhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = "Enterprise RAG + AI Support Copilot"
    # role -> api key. Demo defaults; override in real deployments.
    api_keys: dict[str, str] = field(
        default_factory=lambda: {
            "admin": os.getenv("ADMIN_API_KEY", "admin-demo-key"),
            "agent": os.getenv("AGENT_API_KEY", "agent-demo-key"),
            "viewer": os.getenv("VIEWER_API_KEY", "viewer-demo-key"),
        }
    )
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local").lower()
    )
    embedding_dim: int = 256
    openai_base_url: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )
    # Fused retrieval score below which /answer refuses instead of guessing.
    confidence_threshold: float = field(
        default_factory=lambda: _float_env("CONFIDENCE_THRESHOLD", 0.12)
    )
    chunk_max_chars: int = 800
    chunk_overlap_chars: int = 100


def get_settings() -> Settings:
    """Build fresh settings so env changes in tests take effect."""
    return Settings()
