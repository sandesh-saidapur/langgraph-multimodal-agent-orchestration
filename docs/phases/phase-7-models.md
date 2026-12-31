# Phase 7: Real vision model and LLM router

## Goal

Replace the stand-ins with Claude, without changing the graph and without
making tests depend on the network.

## Design

`models.py` defines two interfaces:

```python
class VisionModel(Protocol):
    def describe(self, image_path: str) -> str: ...

class RouterModel(Protocol):
    def plan(self, question: str) -> RoutePlan: ...
```

`RoutePlan` lists the specialists the question needs (`calculator`,
`retrieval`) and, for the calculator, the arithmetic expression to evaluate.
The image specialist is added by the supervisor whenever an image is attached,
so it never depends on a model.

| Class | Behaviour |
|---|---|
| `MockVisionModel` | Reads the file name, as before |
| `MockRouterModel` | Keyword rules, as before, plus a few number words |
| `ClaudeVisionModel` | Sends the image bytes (JPEG, PNG, GIF or WebP) and asks for a one-sentence description that names any warning lights and their colour |
| `ClaudeRouterModel` | Asks Claude for a `RoutePlan` with structured outputs (`messages.parse`), so the answer is always valid |

`get_vision_model()` and `get_router_model()` pick the class from
`MODEL_PROVIDER` (`mock` by default, or `anthropic`). The Claude classes use
`claude-opus-5-5` unless `CLAUDE_MODEL` says otherwise, enable the API's
server-side refusal fallback, and report token usage to the tracer (Phase 9).

The calculator uses the expression from the plan. The safe evaluator still
checks it, so a model cannot make the service run arbitrary code.

## Files

- `app/models.py`
- `app/graph.py` (supervisor and calculator use the router's plan)
- `app/tests/test_models.py` (the Claude classes, tested with a fake client)
- `requirements.txt` (adds `anthropic`)

## Acceptance criteria

- With no configuration, every test and evaluation case passes offline.
- The Claude classes build the expected requests, parse the replies, and are
  covered by tests that use a fake client.
- Setting `MODEL_PROVIDER=anthropic` and an API key is the only change needed
  to use Claude.

## Later

- An evaluation run against the real models, kept out of CI because it costs
  money, to compare routing accuracy with the mock.
