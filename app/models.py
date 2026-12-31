"""
Phase 7: the vision model and the router, behind interfaces.

The graph only talks to these two interfaces:

    VisionModel.describe(image_path) -> str
    RouterModel.plan(question)       -> RoutePlan

Two implementations of each are provided:

- Mock models (the default). They run offline with simple rules, so tests and
  CI need no network and no API key.
- Claude models. Selected with MODEL_PROVIDER=anthropic. They need the
  `anthropic` package and credentials (ANTHROPIC_API_KEY, or a profile from
  `ant auth login`).

get_vision_model() and get_router_model() choose between them from the
environment, so switching needs no code change.
"""

from __future__ import annotations

import base64
import os
import re
from typing import Literal, Optional, Protocol

from pydantic import BaseModel, Field

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"

Specialist = Literal["calculator", "retrieval"]


class RoutePlan(BaseModel):
    """Which text specialists a question needs."""

    specialists: list[Specialist] = Field(
        description="The specialists to run. 'calculator' for arithmetic, "
                    "'retrieval' for questions answered from the knowledge base.")
    expression: Optional[str] = Field(
        default=None,
        description="For the calculator: the arithmetic expression only, using digits, "
                    "+ - * / and brackets, for example '12 * (3 + 4)'. Null otherwise.")


class VisionModel(Protocol):
    def describe(self, image_path: str) -> str: ...


class RouterModel(Protocol):
    def plan(self, question: str) -> RoutePlan: ...


# --------------------------------------------------------------------------
# Mock models
# --------------------------------------------------------------------------

class MockVisionModel:
    """Pretends to look at an image by reading its file name."""

    def describe(self, image_path: str) -> str:
        name = os.path.basename(image_path).lower()
        if "warning" in name:
            return "a dashboard with an orange engine warning light illuminated"
        return "an image with no recognisable automotive content"


_NUMBER_WORDS = {"plus": "+", "minus": "-", "times": "*", "multiplied by": "*", "divided by": "/"}


class MockRouterModel:
    """Chooses specialists with keyword rules."""

    def plan(self, question: str) -> RoutePlan:
        text = question.strip().lower()
        for word, symbol in _NUMBER_WORDS.items():
            text = re.sub(rf"\b{word}\b", f" {symbol} ", text)
        if re.search(r"\d", text) and re.search(r"[\+\-\*\/]|calculate|what is|how much", text):
            expression = re.sub(r"^(what is|calculate|how much is)\s*", "", text).rstrip(" ?")
            return RoutePlan(specialists=["calculator"], expression=expression)
        return RoutePlan(specialists=["retrieval"])


# --------------------------------------------------------------------------
# Claude models
# --------------------------------------------------------------------------

_MEDIA_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".gif": "image/gif", ".webp": "image/webp",
}

VISION_PROMPT = (
    "You are helping a car technician. Describe this image in one sentence. "
    "If it shows a dashboard, name every warning light that is lit and its colour, "
    "for example 'a dashboard with an orange engine warning light illuminated'. "
    "If it shows nothing automotive, say 'an image with no recognisable automotive content'."
)

ROUTER_SYSTEM = (
    "You route questions for a car-service assistant to specialists. "
    "Choose 'calculator' when the question asks for arithmetic, and put the bare "
    "expression in 'expression'. Choose 'retrieval' for anything answered from a "
    "service manual or general knowledge about cars and companies. Never put anything "
    "except numbers, + - * / and brackets in 'expression'."
)


class _ClaudeBase:
    """Shared client setup for the Claude models."""

    def __init__(self, client=None, model: Optional[str] = None, effort: Optional[str] = None):
        if client is None:
            import anthropic  # imported here so the mock path never needs it
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
        self.effort = effort or os.environ.get("CLAUDE_EFFORT")

    def _common_args(self) -> dict:
        args = {
            "model": self.model,
            "max_tokens": 16000,
            # If the model declines, the API reruns the request on a fallback model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if self.effort:
            args["output_config"] = {"effort": self.effort}
        return args

    def _record(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        try:
            from tracing import record_usage
        except ImportError:  # tracing is optional
            return
        record_usage(getattr(response, "model", self.model),
                     getattr(usage, "input_tokens", 0) or 0,
                     getattr(usage, "output_tokens", 0) or 0)

    @staticmethod
    def _check_refusal(response) -> None:
        if getattr(response, "stop_reason", None) == "refusal":
            raise RuntimeError("The model declined this request.")


class ClaudeVisionModel(_ClaudeBase):
    """Sends the image bytes to Claude and returns a one-sentence description."""

    def describe(self, image_path: str) -> str:
        ext = os.path.splitext(image_path)[1].lower()
        media_type = _MEDIA_TYPES.get(ext)
        if media_type is None:
            raise ValueError(f"unsupported image type: {ext or 'none'}")
        with open(image_path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")

        response = self.client.beta.messages.create(
            **self._common_args(),
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
                    {"type": "text", "text": VISION_PROMPT},
                ],
            }],
        )
        self._record(response)
        self._check_refusal(response)
        text = " ".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        return text.strip()


class ClaudeRouterModel(_ClaudeBase):
    """Asks Claude for a RoutePlan, using structured outputs so the reply always parses."""

    def plan(self, question: str) -> RoutePlan:
        response = self.client.beta.messages.parse(
            **self._common_args(),
            system=ROUTER_SYSTEM,
            messages=[{"role": "user", "content": question}],
            output_format=RoutePlan,
        )
        self._record(response)
        self._check_refusal(response)
        plan = response.parsed_output
        if plan is None or not plan.specialists:
            return RoutePlan(specialists=["retrieval"])
        return plan


# --------------------------------------------------------------------------
# Selection from the environment
# --------------------------------------------------------------------------

def _provider() -> str:
    provider = os.environ.get("MODEL_PROVIDER", "mock").lower()
    if provider not in {"mock", "anthropic"}:
        raise ValueError(f"MODEL_PROVIDER must be 'mock' or 'anthropic', not {provider!r}")
    return provider


def get_vision_model() -> VisionModel:
    return ClaudeVisionModel() if _provider() == "anthropic" else MockVisionModel()


def get_router_model() -> RouterModel:
    return ClaudeRouterModel() if _provider() == "anthropic" else MockRouterModel()
