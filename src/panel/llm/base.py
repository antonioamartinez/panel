"""The provider contract. The graph only ever talks to `LanguageModel`.

A call carries two views of the same input: `prompt`, the rendered text a real model reads,
and `context`, the typed object the prompt was rendered from. Claude ignores `context`; the
deterministic fake reads it, so tests never have to parse prompts back into data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

Role = Literal["planner", "writer", "judge"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ProviderError(RuntimeError):
    """The provider failed after its own retries (network, auth, rate limit, 5xx)."""


class RefusedError(RuntimeError):
    """The provider declined to answer. Retrying the same request will not help."""


class MalformedOutputError(ValueError):
    """The reply was not valid JSON for the requested wire model."""


@dataclass(frozen=True)
class ModelCall[T: BaseModel]:
    role: Role
    key: str  # what the call is about: "plan" or a subtask id; fault injection keys on it
    system: str
    prompt: str
    output: type[T]
    context: BaseModel


@dataclass(frozen=True)
class ModelReply[T: BaseModel]:
    value: T
    input_tokens: int = 0
    output_tokens: int = 0


class LanguageModel(Protocol):
    name: str

    async def complete[T: BaseModel](self, call: ModelCall[T]) -> ModelReply[T]: ...


def parse_output[T: BaseModel](output: type[T], text: str) -> T:
    """Validate raw model text against a wire model, mapping every failure to one type."""
    try:
        return output.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "<root>"
        raise MalformedOutputError(f"{output.__name__}: {where}: {first['msg']}") from exc


def strict_schema(output: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for structured outputs: refs inlined, closed objects, no unsupported keys.

    Pydantic emits `$defs`/`$ref`, titles and length constraints. The structured-output
    grammar wants self-contained, closed objects, so this flattens the schema. Constraints
    that cannot be expressed in the grammar (unique ids, list lengths) are still enforced
    by `parse_output` afterwards, and a violation becomes a `malformed_output` failure.
    """
    raw = output.model_json_schema()
    defs: dict[str, Any] = raw.pop("$defs", {})
    dropped = {"title", "default", "minItems", "maxItems", "minLength", "maxLength", "pattern"}

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            out = {k: walk(v) for k, v in node.items() if k not in dropped}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = sorted(out.get("properties", {}))
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    result: dict[str, Any] = walk(raw)
    json.dumps(result)  # fail loudly here rather than inside the SDK
    return result
