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


# Retrieval set: questions phrased differently from the passages, each with
# the heading of the passage it should find. None means nothing should match.
RETRIEVAL_CASES = [
    ("my check engine light is on, what should I do?",       "Engine warning light"),
    ("the engine light is flashing while I drive",           "Engine warning light"),
    ("red oil can symbol on the dash",                       "Oil pressure warning light"),
    ("car is overheating and the thermometer light is red",  "Coolant temperature warning light"),
    ("battery symbol lit while driving",                     "Battery charging warning light"),
    ("how often should I change the oil?",                   "Oil change interval"),
    ("brakes squeal when I stop",                            "Brake pads and discs"),
    ("what is the legal minimum tread depth?",               "Tread depth"),
    ("should I rotate my tyres?",                            "Tyre rotation"),
    ("when does the timing belt need replacing?",            "Timing belt replacement"),
    ("my car is slow to start on cold mornings",             "Battery care"),
    ("one of my tyres looks flat and an amber light came on", "Tyre pressure warning light"),
    ("where is BMW based?",                                  "BMW"),
    ("which city is Audi from?",                             "Audi"),
    ("what is langgraph used for",                           "LangGraph"),
    ("tell me about Lada",                                   None),
    ("what's the weather tomorrow",                          None),
]
MIN_HIT_AT_1 = 0.8


def run_retrieval_cases() -> bool:
    from retrieval import get_retriever

    retriever = get_retriever()
    hit1 = hit3 = 0
    for question, expected in RETRIEVAL_CASES:
        headings = [h.passage.heading for h in retriever.search(question, k=3)]
        if expected is None:
            ok1 = ok3 = not headings
        else:
            ok1 = headings[:1] == [expected]
            ok3 = expected in headings
        hit1 += ok1
        hit3 += ok3
        print(f"{'PASS' if ok1 else 'FAIL'}  retrieval: {question!r}")
        if not ok1:
            print(f"      expected: {expected!r}  got: {headings}")
    n = len(RETRIEVAL_CASES)
    print(f"\nRetrieval: hit@1 {hit1 / n:.2f}, hit@3 {hit3 / n:.2f} over {n} questions "
          f"(gate: hit@1 >= {MIN_HIT_AT_1})")
    return hit1 / n >= MIN_HIT_AT_1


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
    agent_ok = run_agent_cases()
    print()
    retrieval_ok = run_retrieval_cases()
    return 0 if agent_ok and retrieval_ok else 1


if __name__ == "__main__":
    sys.exit(main())
