"""Integration tests for MultiTierCache across search, content retrieval, and embeddings."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from search_agent.cache_manager import MultiTierCache
from search_agent.content_retriever import retrieve_selected_sources
from search_agent.researcher import _query_openalex_async, _query_tavily_async
from search_agent.semantic_indexer import embed_texts


def test_multi_tier_cache_thread_safety():
    cache = MultiTierCache(cache_db_path=":memory:")
    try:
        def _worker(i):
            cache.set_embedding(f"passage_{i}", [float(i), 1.0])
            return cache.get_embedding(f"passage_{i}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(60)))
        assert results[0] == [0.0, 1.0]
        assert results[59] == [59.0, 1.0]
    finally:
        cache.close()


def test_tier1_search_cache_hits_and_retags_question_id(monkeypatch):
    cache = MultiTierCache(cache_db_path=":memory:")
    monkeypatch.setattr("search_agent.researcher.get_default_cache", lambda: cache)

    class _FakeTavily:
        def __init__(self):
            self.calls = 0

        def search(self, **kwargs):
            self.calls += 1
            return {"results": [{"title": "Hit", "url": "https://example.com", "content": "abc"}]}

    class _FakeOpenAlex:
        def __init__(self):
            self.calls = 0

        def search(self, query_text, question_id=""):
            self.calls += 1
            return [{"source_id": "OA-1", "question_id": question_id, "discovered_by": [{"question_id": question_id}]}]

    tavily = _FakeTavily()
    oa = _FakeOpenAlex()

    res1 = asyncio.run(_query_tavily_async(tavily, "microservices latency"))
    res2 = asyncio.run(_query_tavily_async(tavily, "microservices latency"))
    assert res1 == res2
    assert tavily.calls == 1

    oa1 = asyncio.run(_query_openalex_async(oa, "microservices", "Q1", True))
    oa2 = asyncio.run(_query_openalex_async(oa, "microservices", "Q2", True))
    assert oa.calls == 1
    assert oa1[0]["question_id"] == "Q1"
    assert oa2[0]["question_id"] == "Q2"
    assert oa2[0]["discovered_by"][0]["question_id"] == "Q2"
    cache.close()


def test_tier2_content_cache_skips_tavily_extract(monkeypatch):
    cache = MultiTierCache(cache_db_path=":memory:")
    monkeypatch.setattr("search_agent.content_retriever.get_default_cache", lambda: cache)

    class _FakeTavily:
        def __init__(self):
            self.extract_calls = 0

        def extract(self, urls, extract_depth="basic"):
            self.extract_calls += 1
            return {
                "results": [{"url": u, "raw_content": "Empirical benchmark results " * 30} for u in urls],
                "failed_results": [],
            }

    tavily = _FakeTavily()
    s1 = [{"source_id": "S1", "url": "https://example.com/bench", "content": "short"}]
    stats1 = retrieve_selected_sources(tavily, s1)
    assert tavily.extract_calls == 1
    assert stats1["successes"] == 1 or stats1["partials"] == 1

    # Second run with fresh source dict for same URL should hit Tier 2 cache
    s2 = [{"source_id": "S1", "url": "https://example.com/bench", "content": "short"}]
    stats2 = retrieve_selected_sources(tavily, s2)
    assert tavily.extract_calls == 1
    assert "Empirical benchmark results" in s2[0]["retrieved_content"]
    assert stats2["successes"] == 1 or stats2["partials"] == 1
    cache.close()


def test_tier3_embedding_cache_batches_only_misses(monkeypatch):
    cache = MultiTierCache(cache_db_path=":memory:")
    monkeypatch.setattr("search_agent.semantic_indexer.get_default_cache", lambda: cache)

    class _FakeModels:
        def __init__(self):
            self.batches = []

        def embed_content(self, model, contents):
            self.batches.append(list(contents))
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[float(len(c)), 1.0]) for c in contents]
            )

    client = SimpleNamespace(models=_FakeModels())
    vecs1 = embed_texts(client, ["alpha", "beta"])
    assert len(client.models.batches) == 1
    assert client.models.batches[0] == ["alpha", "beta"]

    # "alpha" is cached, only "gamma" should be sent to Gemini
    vecs2 = embed_texts(client, ["alpha", "gamma"])
    assert len(client.models.batches) == 2
    assert client.models.batches[1] == ["gamma"]
    assert vecs2[0] == vecs1[0]
    assert vecs2[1] == [5.0, 1.0]
    cache.close()
