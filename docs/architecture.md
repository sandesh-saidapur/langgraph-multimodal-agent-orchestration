# Architecture after Phase 9

```mermaid
flowchart LR
    START --> S[supervisor<br/>router model]
    S --> IMG[image subgraph<br/>vision model → retriever]
    S --> CALC[calculator<br/>safe parser]
    S --> RET[retrieval<br/>vector index]
    IMG --> SYN[synthesize]
    CALC --> SYN
    RET --> SYN
    SYN --> REV{review<br/>human approval}
    REV --> FIN[finalize] --> END
```

Every node is wrapped by `tracing.traced`, which adds a span to the `trace`
list in the state.

## Modules in `app/`

| Module | Role |
|---|---|
| `api.py` | FastAPI endpoints: `/health`, `/ask`, `/review/{thread_id}`, `/trace/{thread_id}` |
| `graph.py` | The LangGraph graph and its nodes |
| `models.py` | `VisionModel` and `RouterModel` interfaces, the mocks, and the Claude versions |
| `retrieval.py` | `Retriever` interface and the TF-IDF vector index over `knowledge/` |
| `knowledge/` | The service-manual corpus, one Markdown file per topic, split by heading |
| `tracing.py` | The `traced` decorator, usage recording and the price table |
| `checkpointer.py` | Builds the SQLite, Postgres or in-memory checkpointer from configuration |
| `safe_math.py` | The AST-based arithmetic evaluator |
| `evaluate.py` | The evaluation set; exits non-zero when a case fails |

## Configuration

| Variable | Values | Default |
|---|---|---|
| `MODEL_PROVIDER` | `mock`, `anthropic` | `mock` |
| `CLAUDE_MODEL` | any Claude model id | `claude-opus-5-5` |
| `CLAUDE_EFFORT` | `low`, `medium`, `high`, `xhigh`, `max` | the model's default |
| `ANTHROPIC_API_KEY` | the API key, needed only with `MODEL_PROVIDER=anthropic` | none |
| `CHECKPOINT_BACKEND` | `sqlite`, `postgres`, `memory` | `sqlite` |
| `CHECKPOINT_DB` | SQLite file path | `app/checkpoints.db` |
| `DATABASE_URL` | Postgres connection string, needed only with `postgres` | none |
| `RETRIEVAL_MIN_SCORE` | cosine similarity below which a hit is ignored | `0.12` |
| `UPLOAD_DIR` | where uploaded images are saved | `app/uploads` |
