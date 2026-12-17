"""
Tests for the model classes. The Claude classes are tested with a fake client,
so these tests run offline and cost nothing.
"""

import base64
from types import SimpleNamespace

import pytest

import models
from models import (
    ClaudeRouterModel,
    ClaudeVisionModel,
    MockRouterModel,
    MockVisionModel,
    RoutePlan,
)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        return self.response

    def parse(self, **kwargs):
        self.calls.append(("parse", kwargs))
        return self.response


def fake_client(response):
    messages = FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def _usage(i=100, o=20):
    return SimpleNamespace(input_tokens=i, output_tokens=o)


# -- mocks ------------------------------------------------------------------

def test_mock_router_sends_arithmetic_to_calculator():
    plan = MockRouterModel().plan("what is 12 * (3 + 4)")
    assert plan.specialists == ["calculator"]
    assert plan.expression == "12 * (3 + 4)"


def test_mock_router_understands_number_words():
    plan = MockRouterModel().plan("How much is 3 plus 4?")
    assert plan.specialists == ["calculator"]
    assert plan.expression.replace(" ", "") == "3+4"


def test_mock_router_sends_other_questions_to_retrieval():
    assert MockRouterModel().plan("tell me about Porsche").specialists == ["retrieval"]


def test_mock_vision_reads_file_name():
    assert "warning light" in MockVisionModel().describe("/x/dashboard_warning.jpg")


# -- Claude vision ----------------------------------------------------------

def test_claude_vision_sends_image_bytes(tmp_path):
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG fake")
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="a dashboard with a red oil pressure light")],
        stop_reason="end_turn", usage=_usage(), model="claude-opus-5-5")
    client, messages = fake_client(response)

    description = ClaudeVisionModel(client=client).describe(str(image))

    assert description == "a dashboard with a red oil pressure light"
    kind, kwargs = messages.calls[0]
    assert kind == "create"
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["fallbacks"] == "default"
    image_block = kwargs["messages"][0]["content"][0]
    assert image_block["source"]["media_type"] == "image/png"
    assert base64.b64decode(image_block["source"]["data"]) == b"\x89PNG fake"


def test_claude_vision_rejects_unknown_file_type(tmp_path):
    image = tmp_path / "photo.bmp"
    image.write_bytes(b"BM")
    client, _ = fake_client(None)
    with pytest.raises(ValueError):
        ClaudeVisionModel(client=client).describe(str(image))


def test_claude_vision_raises_on_refusal(tmp_path):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    response = SimpleNamespace(content=[], stop_reason="refusal", usage=_usage(), model="m")
    client, _ = fake_client(response)
    with pytest.raises(RuntimeError):
        ClaudeVisionModel(client=client).describe(str(image))


# -- Claude router ----------------------------------------------------------

def test_claude_router_returns_parsed_plan():
    plan = RoutePlan(specialists=["calculator"], expression="3 + 4")
    response = SimpleNamespace(parsed_output=plan, stop_reason="end_turn", usage=_usage(), model="m")
    client, messages = fake_client(response)

    result = ClaudeRouterModel(client=client, effort="low").plan("how much is three plus four")

    assert result == plan
    kind, kwargs = messages.calls[0]
    assert kind == "parse"
    assert kwargs["output_format"] is RoutePlan
    assert kwargs["output_config"] == {"effort": "low"}


def test_claude_router_falls_back_to_retrieval_on_empty_plan():
    response = SimpleNamespace(parsed_output=None, stop_reason="end_turn", usage=_usage(), model="m")
    client, _ = fake_client(response)
    assert ClaudeRouterModel(client=client).plan("hello").specialists == ["retrieval"]


# -- selection --------------------------------------------------------------

def test_provider_defaults_to_mock(monkeypatch):
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    assert isinstance(models.get_vision_model(), MockVisionModel)
    assert isinstance(models.get_router_model(), MockRouterModel)


def test_unknown_provider_is_refused(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "other")
    with pytest.raises(ValueError):
        models.get_router_model()
