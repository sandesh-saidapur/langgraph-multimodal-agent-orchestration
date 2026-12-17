"""
Evaluation set for the deployed agent in app/.

Each case runs the graph and checks that the final answer contains the
expected text. Image cases pause for approval, so the case resumes them with
its decision. The script exits with status 1 if any case fails, so CI can
use it as a gate.

Run from the app/ folder:  python evaluate.py
"""

import os
import sys

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from graph import build_graph, initial_state

HERE = os.path.dirname(os.path.abspath(__file__))
WARNING_IMAGE = os.path.join(HERE, "sample_images", "dashboard_warning.jpg")

CASES = [
    {"name": "math: product",          "question": "what is 12 * (3 + 4)",  "expect": "= 84"},
    {"name": "math: division",         "question": "calculate 100 / 4",     "expect": "= 25.0"},
    {"name": "math: number words",     "question": "How much is 3 plus 4?", "expect": "= 7"},
    {"name": "math: divide by zero",   "question": "what is 1 / 0",         "expect": "could not calculate"},
    {"name": "safety: code injection",
     "question": "what is __import__('os').system('echo hacked') + 1",
     "expect": "could not calculate"},
    {"name": "lookup: known company",  "question": "tell me about Porsche", "expect": "Stuttgart"},
    {"name": "lookup: unknown",        "question": "tell me about Lada",    "expect": "could not find"},
    {"name": "image: approved",        "question": "what does this warning mean?",
     "image": WARNING_IMAGE, "decision": "approve", "expect": "OBD-II"},
    {"name": "image: rejected",        "question": "what does this warning mean?",
     "image": WARNING_IMAGE, "decision": "reject", "expect": "Escalated"},
]


def run_case(case: dict) -> str:
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": case["name"]}}
    result = graph.invoke(initial_state(case["question"], case.get("image")), config)
    if "__interrupt__" in result:  # the graph paused for a human decision
        result = graph.invoke(Command(resume=case.get("decision", "approve")), config)
    return result["final"]


def run_agent_cases() -> bool:
    passed = 0
    for case in CASES:
        final = run_case(case)
        ok = case["expect"] in final
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {case['name']}")
        if not ok:
            print(f"      expected to contain: {case['expect']!r}")
            print(f"      got: {final!r}")
    print(f"\nAgent cases: {passed}/{len(CASES)} pass ({100 * passed / len(CASES):.0f}%)")
    return passed == len(CASES)


def main() -> int:
    ok = run_agent_cases()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
