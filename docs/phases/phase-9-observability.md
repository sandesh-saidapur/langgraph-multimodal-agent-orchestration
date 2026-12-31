# Phase 9: Tracing and a Postgres checkpointer

## Goal

See where time and money go in each request, and let more than one API
instance serve paused threads.

## Tracing design

- `tracing.traced(name)` wraps each node. It times the node and returns a span
  in the node's update under the `trace` key, which has an `operator.add`
  reducer. Because the trace lives in the graph state, it is saved with the
  checkpoint and survives a pause for review.
- Model classes call `tracing.record_usage(model, input_tokens, output_tokens)`.
  The decorator collects those calls for the node that made them and adds the
  token counts and an estimated cost from a small price table.
- The `review` node reruns when it resumes. The decorator records nothing when
  the node pauses, so the trace shows only the run that finished.
- The API returns a trace summary (total time, tokens and cost, and one line
  per node) on every response, and `GET /trace/{thread_id}` returns the full
  trace of a thread.
- LangSmith tracing still works with no code change: set `LANGSMITH_TRACING=true`
  and `LANGSMITH_API_KEY`.

## Checkpointer design

`checkpointer.make_checkpointer()` reads `CHECKPOINT_BACKEND`:

| Value | Saver | Use |
|---|---|---|
| `sqlite` (default) | `SqliteSaver` on `CHECKPOINT_DB` | One instance, as before |
| `postgres` | `PostgresSaver` on a connection pool to `DATABASE_URL`, with `setup()` run at start | Several instances behind a load balancer |
| `memory` | `MemorySaver` | Tests and the evaluation |

`docker-compose.yml` starts the API with Postgres for a local multi-instance
setup.

## Files

- `app/tracing.py`
- `app/checkpointer.py`
- `app/api.py` (trace in responses, `/trace/{thread_id}`)
- `app/tests/test_tracing.py`
- `app/tests/test_postgres.py` (runs when `TEST_DATABASE_URL` is set)
- `docker-compose.yml`
- `.github/workflows/ci.yml` (a `postgres` job with a Postgres service)

## Acceptance criteria

- Every node appears in the trace with a duration, and model calls add tokens
  and cost.
- An image question paused in one API process can be approved from another
  process that shares the same Postgres database. The Postgres test does this
  with two separate graphs.
- CI runs the Postgres test against a real Postgres.

## Later

- An OpenTelemetry exporter for the spans.
