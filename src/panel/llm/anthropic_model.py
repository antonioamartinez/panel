"""Claude via the official Anthropic SDK. Installed with the `anthropic` extra."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from panel.llm.base import (
    Effort,
    MalformedOutputError,
    ModelCall,
    ModelReply,
    ProviderError,
    RefusedError,
    parse_output,
    strict_schema,
)

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic


class AnthropicModel:
    name = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        effort: Effort = "medium",
        max_tokens: int = 4096,
        timeout_s: float = 60.0,
        client: AsyncAnthropic | None = None,
    ) -> None:
        if client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise ProviderError(
                    "the anthropic provider needs the extra: pip install 'panel[anthropic]'"
                ) from exc
            # Credentials resolve from the environment (ANTHROPIC_API_KEY and friends).
            # The SDK retries 429, 5xx and connection errors twice before raising.
            client = AsyncAnthropic(timeout=timeout_s)
        self._client = client
        self.model = model
        self.effort: Effort = effort
        self.max_tokens = max_tokens

    async def complete[T: BaseModel](self, call: ModelCall[T]) -> ModelReply[T]:
        import anthropic

        try:
            response = await self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=call.system,
                messages=[{"role": "user", "content": call.prompt}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": strict_schema(call.output)},
                },
                # If the model declines on policy grounds, let the API retry on its
                # server-defined fallback model instead of failing the call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"{call.role}: HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"{call.role}: connection failed: {exc}") from exc

        if response.stop_reason == "refusal":
            raise RefusedError(f"{call.role}: the model declined the request")
        if response.stop_reason == "max_tokens":
            raise MalformedOutputError(f"{call.role}: reply truncated at {self.max_tokens} tokens")
        text = "".join(block.text for block in response.content if block.type == "text")
        return ModelReply(
            value=parse_output(call.output, text),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
