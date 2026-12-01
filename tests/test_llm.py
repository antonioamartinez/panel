from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from panel.llm import (
    FakeModel,
    Fault,
    FaultInjector,
    FaultKind,
    MalformedOutputError,
    ModelCall,
    ProviderError,
    RefusedError,
)
from panel.llm.anthropic_model import AnthropicModel
from panel.llm.base import parse_output, strict_schema
from panel.llm.fake import FABRICATED
from panel.models import DraftOutput, JudgeOutput, PlanOutput, Subtask
from panel.prompts import Passage, PlanContext, WriteContext

SUBTASK = Subtask(id="annotations", title="Annotations", query="annotations", key_points=["x"])
WRITE_CTX = WriteContext(
    subtask=SUBTASK,
    passages=[
        Passage(
            number=1,
            source="PEP",
            text="Annotations are stored in the annotations attribute of the function. "
            "Type checkers read annotations to check calls between functions.",
        )
    ],
    min_words=5,
    max_words=80,
)


def write_call() -> ModelCall[DraftOutput]:
    return ModelCall(
        role="writer",
        key="annotations",
        system="s",
        prompt="p",
        output=DraftOutput,
        context=WRITE_CTX,
    )


# ---- schema and parsing ---------------------------------------------------------------


def _objects(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            found.append(node)
        for v in node.values():
            found += _objects(v)
    elif isinstance(node, list):
        for v in node:
            found += _objects(v)
    return found


@pytest.mark.parametrize("model", [PlanOutput, DraftOutput, JudgeOutput])
def test_strict_schema_is_closed_and_self_contained(model: type[Any]) -> None:
    schema = strict_schema(model)
    text = json.dumps(schema)
    assert "$ref" not in text
    assert "$defs" not in text
    for obj in _objects(schema):
        assert obj["additionalProperties"] is False
        assert obj["required"] == sorted(obj["properties"])


def test_parse_output_maps_every_failure_to_one_type() -> None:
    with pytest.raises(MalformedOutputError, match="DraftOutput"):
        parse_output(DraftOutput, '{"body": ')
    with pytest.raises(MalformedOutputError, match="at least one subtask"):
        parse_output(PlanOutput, '{"title": "t", "subtasks": []}')


# ---- fake model -----------------------------------------------------------------------


async def test_fake_planner_splits_clauses_with_unique_ids() -> None:
    ctx = PlanContext(task="Title: alpha beta; alpha beta; gamma", max_subtasks=5)
    call = ModelCall(
        role="planner", key="plan", system="", prompt="", output=PlanOutput, context=ctx
    )
    plan = (await FakeModel().complete(call)).value
    assert plan.title == "Title"
    assert [s.id for s in plan.subtasks] == ["alpha-beta", "alpha-beta-2", "gamma"]


async def test_fake_writer_cites_every_sentence() -> None:
    draft = (await FakeModel().complete(write_call())).value
    assert draft.body
    assert all("[1]" in s for s in draft.body.split(". "))


# ---- fault injection ------------------------------------------------------------------


async def test_faults_follow_their_schedule() -> None:
    model = FaultInjector(
        FakeModel(), [Fault(role="writer", key="annotations", calls=[2], kind=FaultKind.REFUSAL)]
    )
    await model.complete(write_call())
    with pytest.raises(RefusedError):
        await model.complete(write_call())
    await model.complete(write_call())


async def test_fault_kinds() -> None:
    def injector(kind: FaultKind) -> FaultInjector:
        return FaultInjector(FakeModel(), [Fault(role="writer", calls="always", kind=kind)])

    with pytest.raises(ProviderError):
        await injector(FaultKind.PROVIDER_ERROR).complete(write_call())
    with pytest.raises(MalformedOutputError):
        await injector(FaultKind.MALFORMED).complete(write_call())
    bad = (await injector(FaultKind.BAD_CITATION).complete(write_call())).value
    assert "[8]" in bad.body
    fabricated = (await injector(FaultKind.UNSUPPORTED_CLAIM).complete(write_call())).value
    assert FABRICATED in fabricated.body


# ---- Anthropic adapter, against a stub client ------------------------------------------


class StubMessages:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def stub_model(result: Any) -> tuple[AnthropicModel, StubMessages]:
    messages = StubMessages(result)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    model = AnthropicModel(model="claude-sonnet-5-5", client=client)  # type: ignore[arg-type]
    return model, messages


def response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


async def test_anthropic_requests_structured_output_and_parses_it() -> None:
    model, messages = stub_model(response('{"body": "Annotations are stored [1]."}'))
    reply = await model.complete(write_call())
    assert reply.value.body == "Annotations are stored [1]."
    assert (reply.input_tokens, reply.output_tokens) == (120, 30)
    fmt = messages.kwargs["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"] == strict_schema(DraftOutput)
    assert messages.kwargs["model"] == "claude-sonnet-5-5"


async def test_anthropic_refusal_and_truncation_are_typed() -> None:
    with pytest.raises(RefusedError):
        await stub_model(response("", "refusal"))[0].complete(write_call())
    with pytest.raises(MalformedOutputError, match="truncated"):
        await stub_model(response('{"body": "x', "max_tokens"))[0].complete(write_call())
    with pytest.raises(MalformedOutputError):
        await stub_model(response('{"text": "wrong field"}'))[0].complete(write_call())


async def test_anthropic_api_errors_become_provider_errors() -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    overloaded = anthropic.APIStatusError(
        "overloaded", response=httpx.Response(529, request=request), body=None
    )
    with pytest.raises(ProviderError, match="529"):
        await stub_model(overloaded)[0].complete(write_call())
    offline = anthropic.APIConnectionError(request=request)
    with pytest.raises(ProviderError, match="connection"):
        await stub_model(offline)[0].complete(write_call())
