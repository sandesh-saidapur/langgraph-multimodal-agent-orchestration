# LangGraph Multimodal Agent Orchestration

[![CI](https://github.com/sandesh-saidapur/langgraph-multimodal-agent-orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/sandesh-saidapur/langgraph-multimodal-agent-orchestration/actions/workflows/ci.yml)

A LangGraph agent that answers questions about text and images. A supervisor plans which specialists are needed, they run in parallel, and answers based on images wait for a human to approve them before they are shared. The agent is served as a FastAPI web service.

Author: Sandesh Saidapur

## Architecture

```mermaid
flowchart LR
    START --> S[supervisor]
    S --> IMG[image subgraph<br/>vision model → lookup]
    S --> CALC[calculator<br/>safe parser]
    S --> RET[retrieval<br/>vector index]
    IMG --> SYN[synthesize]
    CALC --> SYN
    RET --> SYN
    SYN --> REV{review<br/>human approval}
    REV --> FIN[finalize] --> END
```

- **Supervisor** asks a router model which specialists the input needs. The router is a keyword mock by default or Claude with structured outputs (`MODEL_PROVIDER=anthropic`).
- **Vision model** describes the uploaded image: a file-name mock by default, or Claude reading the pixels.
- **Retrieval** ranks passages of a service-manual corpus (`app/knowledge/*.md`) by TF-IDF cosine similarity and cites the source.
- **Parallel branches:** the image subgraph, calculator and retrieval run in the same step. A reducer (`operator.add`) combines their notes.
- **Human approval:** `interrupt()` pauses the graph before an image-based answer is shared. A SQLite checkpointer saves the paused state, so the approval can come later, even from a new process.
- **Safe maths:** an AST-based evaluator replaces `eval`. It accepts numbers and `+ - * /` and rejects anything else, including expressions written by the router model.
- **Tracing:** every node records a span with its latency, tokens and cost. The trace is saved with the checkpoint and returned by the API.
- **Checkpoints:** SQLite by default, or Postgres (`CHECKPOINT_BACKEND=postgres`) so several API instances share paused threads.

## Results

| Check | Result |
|---|---|
| Agent evaluation (`app/evaluate.py`), 9 cases | 9 / 9 pass |
| Retrieval evaluation, 17 questions | hit@1 0.88, hit@3 1.00 (gate: hit@1 ≥ 0.8) |
| Test suite (`app/tests/`) | 33 tests pass (the Postgres test runs in CI against a Postgres service) |

The agent cases cover arithmetic, number words, division by zero, a code-injection attempt, knowledge lookups, an approved image answer, and a rejected image answer. The retrieval questions are phrased differently from the passages they should find. CI runs everything on each push and pull request, plus a Docker build and smoke test.

## Project layout

```
app/                the deployed service: graph, models, retrieval, tracing, API and tests
app/knowledge/      the service-manual corpus, one Markdown file per topic
docs/               planning documents for Phases 6 to 9
phase1–phase4/      the build-up, one folder per stage, for learning the concepts
Dockerfile          container image for the API
docker-compose.yml  two API instances sharing a Postgres checkpoint store
```

## Run it

Local (Python 3.12+):

```bash
pip install -r requirements-dev.txt
pytest -q                    # run the tests
cd app
python evaluate.py           # run the agent and retrieval evaluation
uvicorn api:app --reload     # then open http://127.0.0.1:8000/docs
```

Container:

```bash
docker build -t multimodal-agent .
docker run -p 8000:8000 multimodal-agent
```

Two instances with Postgres:

```bash
docker compose up --build    # API on ports 8001 and 8002
```

Use Claude for the vision model and router (the mocks stay the default):

```bash
export MODEL_PROVIDER=anthropic
ant auth login               # or: export ANTHROPIC_API_KEY=...
uvicorn api:app
```

All settings are listed in [docs/architecture.md](docs/architecture.md#configuration).

Example requests:

```bash
# A maths question completes immediately
curl -X POST http://127.0.0.1:8000/ask -F "question=what is 12 * (3 + 4)"

# An image question pauses for review
curl -X POST http://127.0.0.1:8000/ask \
  -F "question=what does this warning mean?" \
  -F "image=@dashboard_warning.jpg"

# Approve the paused answer, using the thread_id from the previous response
curl -X POST http://127.0.0.1:8000/review/<thread_id> \
  -H "Content-Type: application/json" -d '{"decision": "approve"}'

# See each node's latency, tokens and cost for that thread
curl http://127.0.0.1:8000/trace/<thread_id>
```

## Design decisions and trade-offs

- **All specialists always start, and each one decides whether to work.** A join waits for every branch, so skipping a branch would stall the graph. The cost is that a skipped branch still starts.
- **Interrupts rerun their node on resume.** The `review` node therefore contains only the approval step, with no side effects before it.
- **The image branch is always added when an image is attached,** so that choice never depends on a model. The router only chooses among the text specialists.
- **The trace lives in the graph state,** so it is saved with the checkpoint and a paused thread keeps its spans. A node that pauses records no span until it finishes.
- **TF-IDF before embeddings.** It needs no dependency or API key and is easy to inspect. The `Retriever` interface lets an embedding index replace it, and the retrieval evaluation will show whether that helps.
- **The API accepts uploads but keeps only the file name.** The client cannot choose a path on the server.

## Limitations

- The mock models are still the default, so the deployed answers are only as good as the keyword router and file-name vision model unless `MODEL_PROVIDER=anthropic` is set. The Claude classes are tested with a fake client; they have not been evaluated against the real API in CI, because that costs money.
- TF-IDF matches words, not meaning. Two retrieval questions miss at rank 1 ("brakes squeal" and "rotate my tyres") because the words differ from the passage.
- The answer is the joined specialist notes, not a written reply.
- The review endpoint has no authentication.

## Roadmap

Phases 6 to 9 are done; see [docs/roadmap.md](docs/roadmap.md). Next:

- An embedding retriever behind the same interface, compared on the retrieval set.
- An LLM synthesizer that writes the answer from the notes, with citations.
- Authentication on the review endpoint.
- An OpenTelemetry exporter for the spans.
