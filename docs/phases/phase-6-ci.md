# Phase 6: Continuous integration

## Goal

Every push and pull request runs the tests, the evaluation set and a Docker
build, so a change that breaks the agent cannot reach `main` unnoticed.

## Design

A GitHub Actions workflow, `.github/workflows/ci.yml`, with three jobs:

| Job | What it does |
|---|---|
| `test` | Installs the requirements, runs `ruff` for errors, runs `pytest` in `app/` |
| `evaluate` | Runs `python evaluate.py` in `app/`, which exits non-zero if any case fails, and uploads the report |
| `docker` | Builds the image, starts it, waits for `/health`, sends one maths question, and checks the answer |

The evaluation set moves from `phase4/evaluate.py` into `app/evaluate.py`, so
it tests the code that ships rather than the Phase 4 copy. The Phase 4 file
stays as a record of the build-up.

All jobs run offline with the mock models, so the workflow needs no secrets.
Phase 9 adds a fourth job that runs the checkpointer tests against Postgres.

## Files

- `.github/workflows/ci.yml`
- `app/evaluate.py`
- `pyproject.toml` (ruff and pytest settings)

## Acceptance criteria

- The workflow runs on pushes to `main` and on every pull request.
- A failing test, a failing evaluation case or a broken Dockerfile fails the run.
- The README shows a CI badge.

## Later

- Publish the image to GitHub Container Registry on a tagged release.
