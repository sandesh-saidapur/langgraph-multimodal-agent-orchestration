# Roadmap: Phases 6 to 9

## Where Phase 5 left the project

The service works end to end: a supervisor plans, three specialists run in
parallel, image answers pause for human approval, and checkpoints persist in
SQLite. Seven API tests and eight agent evaluation cases pass.

The README lists what is still a stand-in:

| Gap | Effect |
|---|---|
| The vision model reads the file name, not the pixels | Any image not named `*warning*` gets a useless description |
| The router is a keyword rule | "How much is 3 plus 4?" goes to retrieval, not the calculator |
| The knowledge base is a five-entry dictionary matched by substring | Questions that do not contain an exact key find nothing |
| Nothing runs in CI, and the Docker image was never built there | A broken change can reach `main` unnoticed |
| No tracing | There is no way to see which node is slow or what a request costs |
| SQLite checkpoints | Only one API instance can run, because the paused state lives on one disk |

## Order of work

The order puts the safety net first, so every later phase lands with tests
running on each push.

1. **Phase 6, CI.** GitHub Actions runs the API tests, the evaluation set and
   a Docker build with a smoke test. The evaluation moves into `app/` so it
   tests the code that ships, and it exits non-zero on a failure.
2. **Phase 7, real models.** A Claude vision model and a Claude router,
   selected by `MODEL_PROVIDER=anthropic`. The mocks stay the default, so tests
   and CI run offline with no API key.
3. **Phase 8, retrieval.** A TF-IDF vector index over a Markdown service-manual
   corpus replaces the dictionary, behind a `Retriever` interface that an
   embedding index can later replace. The evaluation gains retrieval cases and
   a hit-rate metric.
4. **Phase 9, observability and scale.** Each node records a span with its
   latency, and model calls add token counts and cost. The trace is saved in
   the graph state and returned by the API. A Postgres checkpointer, selected
   by `CHECKPOINT_BACKEND=postgres`, lets several API instances share paused
   threads. CI tests it against a Postgres service container.

## Principles kept from Phases 1 to 5

- The graph's shape does not change when a component is swapped. Models,
  retrievers and checkpointers are chosen by configuration.
- Offline by default. Every test runs without network access or keys.
- Nodes that can be resumed (the `review` node) have no side effects before
  the interrupt.

## After Phase 9

- An embedding retriever (for example a hosted embedding model or a local
  sentence-transformer) behind the same `Retriever` interface.
- An LLM synthesizer that writes a fluent answer from the notes, with citations
  to the manual sections.
- Authentication on the review endpoint, so only technicians can approve.
- An OpenTelemetry exporter for the spans, for teams that run a tracing backend.
