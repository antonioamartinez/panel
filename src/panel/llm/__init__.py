from __future__ import annotations

from typing import TYPE_CHECKING

from panel.llm.base import (
    LanguageModel,
    MalformedOutputError,
    ModelCall,
    ModelReply,
    ProviderError,
    RefusedError,
    Role,
)
from panel.llm.fake import FakeModel, Fault, FaultInjector, FaultKind

if TYPE_CHECKING:
    from panel.config import Settings

__all__ = [
    "FakeModel",
    "Fault",
    "FaultInjector",
    "FaultKind",
    "LanguageModel",
    "MalformedOutputError",
    "ModelCall",
    "ModelReply",
    "ProviderError",
    "RefusedError",
    "Role",
    "build_model",
]


def build_model(settings: Settings) -> LanguageModel:
    if settings.provider == "anthropic":
        from panel.llm.anthropic_model import AnthropicModel

        return AnthropicModel(
            model=settings.anthropic_model,
            effort=settings.anthropic_effort,
            max_tokens=settings.anthropic_max_tokens,
            timeout_s=settings.call_timeout_s,
        )
    return FakeModel()
