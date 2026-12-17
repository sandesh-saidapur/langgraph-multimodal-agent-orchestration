"""
Postgres checkpointer test (Phase 9). Runs only when TEST_DATABASE_URL is set,
for example in CI, where a Postgres service container provides it:

    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres pytest -q
"""

import os
import uuid

import pytest
from langgraph.types import Command

from graph import build_graph, initial_state

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
WARNING_IMAGE = os.path.join(os.path.dirname(__file__), "..", "sample_images", "dashboard_warning.jpg")

pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")


def test_pause_in_one_instance_and_approve_in_another():
    from checkpointer import make_postgres_checkpointer

    # Two graphs with separate connection pools stand in for two API instances.
    instance_a = build_graph(checkpointer=make_postgres_checkpointer(DATABASE_URL, max_size=2))
    instance_b = build_graph(checkpointer=make_postgres_checkpointer(DATABASE_URL, max_size=2))
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    first = instance_a.invoke(initial_state("what does this warning mean?", WARNING_IMAGE), config)
    assert "__interrupt__" in first

    assert instance_b.get_state(config).next == ("review",)
    result = instance_b.invoke(Command(resume="approve"), config)
    assert "OBD-II" in result["final"]
    assert [s["node"] for s in result["trace"]].count("review") == 1
