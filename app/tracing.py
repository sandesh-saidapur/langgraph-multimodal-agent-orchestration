"""
Phase 9: per-node tracing of latency, tokens and cost.

Wrap a node with @traced("name"). The wrapper times the node and adds one span
to the node's update under the "trace" key. The state declares that key with
an operator.add reducer, so spans from parallel branches are combined, and the
trace is saved in the checkpoint with the rest of the state. It therefore
survives a pause for human review.

Model wrappers call record_usage() after each API call. The usage is collected
for the node that is running and added to its span with an estimated cost.

A node that pauses (interrupt) raises an exception, so no span is recorded for
the paused attempt. When it resumes and finishes, its span is recorded once.
"""

from __future__ import annotations

import functools
import time
from contextvars import ContextVar
from typing import Callable, Optional

# US dollars per million tokens: (input, output). Unknown models cost 0.
PRICES_PER_MTOK = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

_usage: ContextVar[Optional[list]] = ContextVar("node_usage", default=None)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def record_usage(model: str, input_tokens: int, output_tokens: int) -> None:
    """Called by model wrappers. Does nothing outside a traced node."""
    calls = _usage.get()
    if calls is not None:
        calls.append({"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens})


def traced(name: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(state, *args, **kwargs):
            calls: list = []
            token = _usage.set(calls)
            start = time.perf_counter()
            try:
                update = fn(state, *args, **kwargs)
            finally:
                _usage.reset(token)
            elapsed_ms = (time.perf_counter() - start) * 1000

            input_tokens = sum(c["input_tokens"] for c in calls)
            output_tokens = sum(c["output_tokens"] for c in calls)
            span = {
                "node": name,
                "ms": round(elapsed_ms, 2),
                "ran": bool(update),
                "model_calls": len(calls),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": round(sum(estimate_cost(c["model"], c["input_tokens"], c["output_tokens"])
                                      for c in calls), 6),
            }
            update = dict(update or {})
            update["trace"] = [span]
            return update
        return wrapper
    return decorator


def summarize(trace: list[dict]) -> dict:
    """Totals and one line per node, for API responses and logs."""
    return {
        "total_ms": round(sum(s["ms"] for s in trace), 2),
        "model_calls": sum(s["model_calls"] for s in trace),
        "input_tokens": sum(s["input_tokens"] for s in trace),
        "output_tokens": sum(s["output_tokens"] for s in trace),
        "cost_usd": round(sum(s["cost_usd"] for s in trace), 6),
        "nodes": [{"node": s["node"], "ms": s["ms"], "ran": s["ran"]} for s in trace],
    }
