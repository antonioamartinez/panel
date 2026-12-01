from __future__ import annotations

from pathlib import Path

import pytest

from panel.config import Settings
from panel.retrieval import EvidenceIndex

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def index() -> EvidenceIndex:
    return EvidenceIndex.from_directory(ROOT / "data" / "corpus")


@pytest.fixture
def settings() -> Settings:
    # Ignore any local .env so tests never reach a real provider.
    return Settings(_env_file=None, provider="fake", call_timeout_s=0.2)  # type: ignore[call-arg]
