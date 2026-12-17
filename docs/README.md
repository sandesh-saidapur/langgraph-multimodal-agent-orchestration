# Project documents

Planning documents for the phases after Phase 5. Phases 1 to 5 built the agent
step by step and ended with the FastAPI service in `app/`. These documents plan
and record the next four phases.

| Document | What it covers |
|---|---|
| [roadmap.md](roadmap.md) | Where the project stands, the gaps, and the order of Phases 6 to 9 |
| [architecture.md](architecture.md) | How the service fits together after Phase 9, and the configuration switches |
| [phases/phase-6-ci.md](phases/phase-6-ci.md) | Continuous integration: tests, evaluation and a Docker smoke test on every push |
| [phases/phase-7-models.md](phases/phase-7-models.md) | A real vision model and LLM router behind the existing interfaces |
| [phases/phase-8-retrieval.md](phases/phase-8-retrieval.md) | Vector retrieval over a service-manual corpus, with retrieval evaluation |
| [phases/phase-9-observability.md](phases/phase-9-observability.md) | Per-node tracing of latency, tokens and cost, and a Postgres checkpointer |

Each phase document has the same parts: goal, design, files, acceptance
criteria, and what is left for later.
