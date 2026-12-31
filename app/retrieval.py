"""
Phase 8: vector retrieval over the service-manual corpus in knowledge/.

Each Markdown file in knowledge/ is split at its "## " headings into
passages. Every passage becomes a TF-IDF vector, normalised to length 1, and a
query is ranked against them by cosine similarity. The index is pure Python,
so it adds no dependency and builds in milliseconds.

The graph only uses the Retriever interface, so an embedding index can
replace TfidfRetriever later without changing the graph.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Protocol

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
DEFAULT_MIN_SCORE = 0.12

STOPWORDS = frozenset("""
a about after all also an and any are as at be because been before being but by can could
did do does doing for from had has have having he her here his how i if in into is it its
me mean means my no not of on once or other our out should so some such tell than that the
their them then there these they this those through to too under until up very was we were
what when where which while who why will with would you your
""".split())


@dataclass(frozen=True)
class Passage:
    source: str
    heading: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source} › {self.heading}"


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Hit]: ...


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        if word in STOPWORDS or len(word) < 2:
            continue
        # A light plural rule, so "lights" matches "light" and "tyres" matches "tyre".
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


def load_passages(directory: str = KNOWLEDGE_DIR) -> list[Passage]:
    passages = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(directory, name), encoding="utf-8") as f:
            content = f.read()
        for block in re.split(r"^## ", content, flags=re.MULTILINE)[1:]:
            heading, _, body = block.partition("\n")
            body = " ".join(body.split())
            if body:
                passages.append(Passage(source=name, heading=heading.strip(), text=body))
    return passages


class TfidfRetriever:
    """Ranks passages by cosine similarity of TF-IDF vectors."""

    def __init__(self, passages: list[Passage], min_score: Optional[float] = None):
        if min_score is None:
            min_score = float(os.environ.get("RETRIEVAL_MIN_SCORE", DEFAULT_MIN_SCORE))
        self.passages = passages
        self.min_score = min_score

        # The heading counts twice, because it names what the passage is about.
        docs = [tokenize(f"{p.heading} {p.heading} {p.text}") for p in passages]
        df = Counter(term for doc in docs for term in set(doc))
        n = len(docs)
        self.idf = {term: math.log((n + 1) / (count + 1)) + 1 for term, count in df.items()}
        self.vectors = [self._vector(doc) for doc in docs]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(t for t in tokens if t in self.idf)
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = self._vector(tokenize(query))
        if not q:
            return []
        scored = []
        for passage, vec in zip(self.passages, self.vectors):
            score = sum(weight * vec.get(term, 0.0) for term, weight in q.items())
            if score >= self.min_score:
                scored.append(Hit(passage, round(score, 4)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]


_default: Optional[TfidfRetriever] = None


def get_retriever() -> Retriever:
    """The retriever over knowledge/, built once per process."""
    global _default
    if _default is None:
        _default = TfidfRetriever(load_passages())
    return _default
