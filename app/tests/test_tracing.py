"""Tests for per-node tracing (Phase 9)."""

import os

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import graph as graph_module
from graph import build_graph, initial_state
from models import MockRouterModel
from tracing import estimate_cost, record_usage, summarize, traced

WARNING_IMAGE = os.path.join(os.path.dirname(__file__), "..", "sample_images", "dashboard_warning.jpg")


def test_traced_adds_span_with_usage_and_cost():
    @traced("demo")
    def node(state):
        record_usage("claude-opus-5-5", 1_000, 100)
        return {"x": 1}

    update = node({})
    span = update["trace"][0]
    assert update["x"] == 1
    assert span["node"] == "demo" and span["ran"] is True
    assert span["input_tokens"] == 1_000 and span["output_tokens"] == 100
    assert span["cost_usd"] == round(estimate_cost("claude-opus-5-5", 1_000, 100), 6) == 0.006


def test_record_usage_outside_a_node_is_ignored():
    record_usage("claude-opus-5-5", 10, 10)  # must not raise


def test_every_node_appears_in_the_trace():
    g = build_graph(checkpointer=MemorySaver())
    result = g.invoke(initial_state("what is 2 + 2"), {"configurable": {"thread_id": "t1"}})
    nodes = {s["node"] for s in result["trace"]}
    assert nodes == {"supervisor", "image_branch", "calculator", "retrieval",
                     "synthesize", "review", "finalize"}
    ran = {s["node"]: s["ran"] for s in result["trace"]}
    assert ran["calculator"] and not ran["retrieval"]


def test_paused_review_is_traced_once_after_resume():
    g = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t2"}}
    first = g.invoke(initial_state("what does this warning mean?", WARNING_IMAGE), config)
    assert "__interrupt__" in first
    assert "review" not in {s["node"] for s in g.get_state(config).values["trace"]}

    result = g.invoke(Command(resume="approve"), config)
    assert [s["node"] for s in result["trace"]].count("review") == 1


def test_model_usage_reaches_the_trace(monkeypatch):
    class CountingRouter:
        def plan(self, question):
            record_usage("claude-haiku-5-5", 200, 20)
            return MockRouterModel().plan(question)

    monkeypatch.setattr(graph_module, "router_model", CountingRouter())
    g = build_graph(checkpointer=MemorySaver())
    result = g.invoke(initial_state("tell me about Audi"), {"configurable": {"thread_id": "t3"}})
    summary = summarize(result["trace"])
    assert summary["model_calls"] == 1
    assert summary["input_tokens"] == 200
    assert summary["cost_usd"] > 0
