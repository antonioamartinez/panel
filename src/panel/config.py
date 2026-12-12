"""Runtime configuration, read from environment variables prefixed with PANEL_."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from panel.llm.base import Effort

ProviderKind = Literal["fake", "anthropic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PANEL_", env_file=".env", extra="ignore")

    provider: ProviderKind = "fake"
    corpus_dir: Path = Path("data/corpus")
    # SQLite file for checkpointed runs (`panel run --run-id`, `panel resume`, `panel rounds`).
    checkpoint_db: Path = Path("panel-runs.sqlite")

    max_subtasks: int = Field(default=5, ge=1, le=8)
    plan_attempts: int = Field(default=2, ge=1)
    max_attempts: int = Field(default=3, ge=1, description="Writer attempts per section")
    judge_attempts: int = Field(default=2, ge=1, description="Judge calls per draft")
    call_timeout_s: float = Field(default=90.0, gt=0)
    max_concurrency: int = Field(default=4, ge=1)

    top_k: int = Field(default=4, ge=1, le=10)
    min_evidence_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    min_words: int = Field(default=25, ge=1)
    max_words: int = Field(default=160, ge=10)

    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_effort: Effort = "medium"
    anthropic_max_tokens: int = 4096


# Settings that belong to the process rather than the run: where the checkpoints are, and the
# model. Resume checks the model instead of taking it from the run, so finishing a Claude run
# always needs `--provider anthropic` and is never a surprise.
PER_PROCESS = frozenset({"checkpoint_db", "provider", "anthropic_model"})


def settings_for_run(saved: Mapping[str, Any], current: Settings) -> Settings:
    """The settings a checkpointed run started with, so a resume finishes it the same way."""
    return Settings.model_validate({**saved, **current.model_dump(include=set(PER_PROCESS))})


DEMO_TASK = (
    "Brief for a team adopting type hints: what function annotations are for; "
    "how variable annotations work; generic types in standard collections; "
    "how dataclasses use annotations"
)
