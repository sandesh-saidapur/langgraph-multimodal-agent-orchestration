"""Tests for the TF-IDF retriever and the knowledge corpus."""

from retrieval import Passage, TfidfRetriever, get_retriever, load_passages, tokenize


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What do the warning lights mean?") == ["warning", "light"]


def test_corpus_is_split_into_passages():
    passages = load_passages()
    headings = {p.heading for p in passages}
    assert {"Engine warning light", "Porsche", "Tread depth"} <= headings
    assert all(p.text for p in passages)


def test_finds_passage_without_exact_keyword():
    hits = get_retriever().search("my check engine light came on")
    assert hits[0].passage.heading == "Engine warning light"
    assert "OBD-II" in hits[0].passage.text


def test_unrelated_question_finds_nothing():
    assert get_retriever().search("tell me about Lada") == []


def test_scores_are_sorted_and_above_threshold():
    retriever = TfidfRetriever([
        Passage("a.md", "Oil", "engine oil change every year"),
        Passage("b.md", "Tyres", "tyre tread depth and pressure"),
        Passage("c.md", "Oil pressure", "low oil pressure warning light"),
    ], min_score=0.05)
    hits = retriever.search("oil pressure light", k=3)
    assert [h.passage.heading for h in hits][0] == "Oil pressure"
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    assert all(h.score >= 0.05 for h in hits)


def test_citation_names_file_and_heading():
    hit = get_retriever().search("where is Porsche headquartered")[0]
    assert hit.passage.citation == "manufacturers.md › Porsche"
