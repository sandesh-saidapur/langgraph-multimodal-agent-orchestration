# Phase 8: Vector retrieval over a service manual

## Goal

Replace the five-entry dictionary with retrieval over a document corpus, and
measure how well it finds the right passage.

## Design

- **Corpus.** `app/knowledge/` holds Markdown files, one per topic (warning
  lights, maintenance, tyres, manufacturers, the framework). Each `##` heading
  starts a passage. Adding a file adds knowledge with no code change.
- **Index.** `TfidfRetriever` tokenises each passage, removes common words,
  weights terms by TF-IDF and stores one normalised vector per passage. A query
  becomes a vector in the same space, and passages are ranked by cosine
  similarity. It is pure Python, so it needs no new dependency and builds in
  milliseconds.
- **Threshold.** Hits below `RETRIEVAL_MIN_SCORE` are dropped, so an unrelated
  question still gets "I could not find an answer" instead of a weak match.
- **Interface.** `Retriever.search(query, k) -> list[Hit]`, where a `Hit` has
  the passage text, its source file and heading, and the score. An embedding
  retriever can replace the TF-IDF one behind this interface.
- **Citations.** Retrieval notes name their source, for example
  `[retrieval] (warning-lights.md › Engine warning light) ...`.

## Evaluation

`evaluate.py` gains a retrieval section: questions phrased differently from
the passages, each with the passage it should find. It reports hit@1 and
hit@3, and the run fails if hit@1 drops below 0.8.

## Files

- `app/retrieval.py`
- `app/knowledge/*.md`
- `app/graph.py` (the retrieval node and the image lookup use the retriever)
- `app/tests/test_retrieval.py`
- `app/evaluate.py`

## Acceptance criteria

- The existing cases still pass ("tell me about Porsche" finds Stuttgart, an
  unknown company finds nothing, the warning-light image finds the OBD-II advice).
- New questions with no exact keyword match find the right passage.
- hit@1 is at least 0.8 on the retrieval set.

## Later

- An embedding retriever behind the same interface, compared on the same set.
