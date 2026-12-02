"""Regression tests for bug fixes across routing, indexing, retrieval, extraction, and reporting."""

import asyncio
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from main import Breaker, route_patient
from reports.html_renderer import render_html_report
from search_agent.content_retriever import retrieve_selected_sources
from search_agent.evidence_extractor import extract_evidence_from_sources_batch
from search_agent.evidence_sufficiency import evaluate_evidence_sufficiency
from search_agent.evidence_validator import EvidenceValidator
from search_agent.researcher import run_targeted_research_async
from search_agent.semantic_indexer import (
    chunk_and_filter_document,
    prompt_specific_search,
    stem_word,
)
from search_agent.source_providers import EuropePMCProvider, OpenAlexProvider
from search_agent.summary_generator import build_research_context
from synthesizer.calibrated_synthesizer import save_research_report


def test_route_patient_fails_fast_when_all_models_permanently_disabled():
    import main as main_mod

    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker()
    try:
        def _not_found(model):
            raise RuntimeError("404 NOT_FOUND")

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="permanently unavailable|out of quota"):
            route_patient(["m1", "m2"], _not_found, retries=0, round_deadline=5.0, total_deadline=30.0, wait=5.0)
        assert time.perf_counter() - t0 < 1.0
    finally:
        main_mod.breaker = orig_breaker


def test_route_patient_fails_fast_on_fatal_runtime_error():
    import main as main_mod

    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker()
    try:
        def _fatal(model):
            raise RuntimeError("401 API_KEY_INVALID")

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="401 API_KEY_INVALID"):
            route_patient(["m1", "m2"], _fatal, retries=0, round_deadline=5.0, total_deadline=30.0, wait=5.0)
        assert time.perf_counter() - t0 < 1.0
    finally:
        main_mod.breaker = orig_breaker


def test_stem_word_thread_safety():
    words = ["running", "microbenchmarking", "generalizations", "studies", "architecture"] * 40
    expected = [stem_word(w) for w in words]
    with ThreadPoolExecutor(max_workers=8) as pool:
        actual = list(pool.map(stem_word, words))
    assert actual == expected


def test_prompt_specific_search_handles_none_scores_over_40_candidates():
    candidates = [
        {"source_id": f"S{i}", "title": f"Paper {i}", "content": "microservices scalability", "score": None}
        for i in range(45)
    ]
    ranked = prompt_specific_search(None, "microservices scalability", candidates, top_k=5)
    assert len(ranked) == 5


def test_chunk_and_filter_document_forwards_window_and_overlap(monkeypatch):
    captured = {}

    def _fake_extract(gemini_client, document_text, query_prompt, top_k=5, min_chars_to_chunk=3000, chunk_size_words=350, overlap_words=50):
        captured["chunk_size_words"] = chunk_size_words
        captured["overlap_words"] = overlap_words
        return document_text, []

    monkeypatch.setattr("search_agent.semantic_indexer.extract_relevant_passages", _fake_extract)
    out = chunk_and_filter_document("hello world", query="hello", window_words=120, overlap_words=25)
    assert out == "hello world"
    assert captured == {"chunk_size_words": 120, "overlap_words": 25}


def test_retrieve_selected_sources_handles_none_fields_and_none_tavily():
    sources = [
        {"source_id": "S1", "url": None, "content": None},
        {"source_id": "S2", "url": "https://example.com/paper", "content": None},
    ]
    stats = retrieve_selected_sources(None, sources)
    assert stats["attempts"] == 2
    assert sources[0]["content_status"] == "failed"


def test_source_providers_doi_and_none_journal():
    provider = OpenAlexProvider()
    item = {
        "id": "https://openalex.org/W1",
        "title": "Test",
        "doi": "http://doi.org/10.1000/xyz",
        "authorships": [],
    }
    converted = provider._convert(item, "query", "Q1")
    assert converted["doi"] == "http://doi.org/10.1000/xyz"
    assert converted["url"] == "http://doi.org/10.1000/xyz"

    epmc = EuropePMCProvider()
    epmc_item = {"id": "123", "title": "Paper", "journalInfo": {"journal": None}}
    epmc_conv = epmc._convert(epmc_item, "query", "Q1")
    assert epmc_conv["venue"] == "Europe PMC"


def test_targeted_research_matches_questions_without_id():
    targeted = [
        {
            "question": {"question": "Does caching reduce latency?"},
            "targeted_queries": [{"query_text": "caching latency benchmark", "query_type": "normal"}],
        }
    ]
    # Should not crash or drop queries due to missing id
    pkg = asyncio.run(run_targeted_research_async(None, "caching", targeted))
    assert len(pkg) == 0


def test_batch_extractor_handles_none_content():
    out = extract_evidence_from_sources_batch(
        None,
        {"id": "Q1", "question": "Test?"},
        [{"source_id": "S1", "retrieved_content": None, "content": None}],
        model="gpt-test",
    )
    assert out == []


def test_evidence_validator_preserves_mixed_stance():
    stance = EvidenceValidator.calibrate_context_and_stance(
        {"stance": "mixed", "claim": "Results vary across workloads.", "evidence": [{"evidence_text": "Results vary."}]},
        {"requires_counter_evidence": False},
    )
    assert stance == "mixed"


def test_evaluate_evidence_sufficiency_accepts_dict_sources():
    res = evaluate_evidence_sufficiency(
        {"id": "Q1", "question": "Test?"},
        extraction_findings=[],
        selection_bundle={
            "per_question_selection": {
                "Q1": {"selected_sources": [{"source_id": "S1", "content_status": "full"}]}
            }
        },
    )
    assert res["successful_retrieval_count"] == 1


def test_summary_build_context_handles_none_fields_and_author_variants():
    ctx = build_research_context(
        [
            {"source_id": "S1", "content": None, "authors": "Alice Smith"},
            {"source_id": "S2", "content": "Valid text", "authors": [{"name": "Bob"}, {"name": "Carol"}, {"name": "Dave"}]},
        ],
        extraction_bundle={"all_findings": [{"finding_id": "F1", "claim": "Claim", "stance": None, "source_ids": ["S1"]}]},
    )
    assert "Authors: Alice Smith" in ctx
    assert "Authors: Bob, Carol et al." in ctx
    assert "(CONTEXT, sources: S1)" in ctx


def test_save_research_report_bare_filename_and_separate_json_dir():
    with tempfile.TemporaryDirectory() as tmp:
        orig_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            save_research_report(
                {"report_markdown": "# Title"},
                md_path="bare_report.md",
                json_path=os.path.join("nested", "report.json"),
            )
            assert os.path.exists("bare_report.md")
            assert os.path.exists(os.path.join("nested", "report.json"))
        finally:
            os.chdir(orig_cwd)


def test_html_renderer_uses_quantitative_evidence_model_fields(tmp_path):
    report_data = {
        "topic": "Microservices vs Monolith",
        "epistemic_calibration": {"confidence_score": 0.8, "confidence_tier": "HIGH", "tier_description": "Strong"},
    }
    evidence_data = {
        "sources": [{"source_id": "S1", "title": "Study 1", "url": "https://example.com"}],
        "questions": [
            {
                "question_id": "Q1",
                "question": "Throughput?",
                "findings": [
                    {
                        "finding_id": "F1",
                        "claim": "Microservices improved p99 latency.",
                        "stance": "support",
                        "source_ids": ["S1"],
                        "evidence": [{"evidence_text": "Latency dropped from 120ms to 45ms."}],
                        "quantitative_evidence": [
                            {
                                "metric": "p99 Latency",
                                "experimental_score": "45 ms",
                                "baseline_score": "120 ms",
                                "absolute_difference": "-75 ms",
                                "model": "Kubernetes Cluster",
                                "dataset": "Production Trace",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    html_path = tmp_path / "report.html"
    html_out = render_html_report(
        report_data,
        evidence_data,
        {"questions": [{"id": "Q1"}]},
        output_path=str(html_path),
    )
    assert "p99 Latency" in html_out
    assert "45 ms" in html_out
    assert "120 ms" in html_out
    assert "-75 ms" in html_out
    assert "Kubernetes Cluster | Production Trace" in html_out
    assert "Healthy adults" not in html_out
    assert "Working Memory Metric" not in html_out


def test_profiler_llm_observability_and_reconciliation(tmp_path):
    from search_agent.latency_profiler import RunProfiler, record_llm_request

    with RunProfiler(topic="Observability Test", metrics_dir=str(tmp_path), enabled=True) as prof:
        with prof.measure_stage("planning"):
            time.sleep(0.02)
            record_llm_request(
                requested_model="gemini-3.5-flash",
                actual_model="gemini-3.5-flash",
                role="planner",
                duration_seconds=0.02,
                attempt=1,
                total_attempts=1,
                success=True,
                prompt_tokens=100,
                candidate_tokens=50,
                total_tokens=150,
            )

    report = prof.to_dict()
    assert "timing_reconciliation" in report
    rec = report["timing_reconciliation"]
    assert rec["total_wall_clock_seconds"] >= rec["measured_stage_union_seconds"]
    assert rec["unattributed_seconds"] >= 0.0
    assert report["llm_observability"]["summary"]["successful_calls"] == 1
    assert report["llm_observability"]["summary"]["models_used"] == ["gemini-3.5-flash"]


def test_unified_synthesis_skips_redundant_summary_call(monkeypatch, tmp_path):
    from search_agent.orchestrator import ResearchOrchestrator
    from search_agent.researcher import ResearchPackage

    summary_calls = []
    synth_calls = []

    def _fake_summary(*args, **kwargs):
        summary_calls.append(1)
        return "SHOULD NOT BE CALLED"

    class _FakeSynthesizer:
        def __init__(self, gemini_client=None, model="gemini-3.5-flash"):
            pass

        def synthesize(self, topic, plan, evidence_data):
            synth_calls.append(1)
            return {
                "schema_version": "1.0",
                "phase": "phase_3_synthesizer",
                "topic": topic,
                "epistemic_calibration": {"confidence_score": 0.75, "confidence_tier": "MODERATE", "tier_description": "Ok"},
                "report_markdown": "# Report\n\n## 1. Executive Summary\nUnified summary text.\n\n## 2. Details\nMore details.",
            }

    monkeypatch.setattr("search_agent.orchestrator.generate_research_summary", _fake_summary)
    monkeypatch.setattr("synthesizer.calibrated_synthesizer.CalibratedSynthesizer", _FakeSynthesizer)
    monkeypatch.setattr("synthesizer.calibrated_synthesizer.save_research_report", lambda *a, **kw: None)
    monkeypatch.setattr("reports.html_renderer.render_html_report", lambda *a, **kw: "")

    orch = ResearchOrchestrator(gemini_client=None, tavily_client=None, max_retries=0)
    monkeypatch.setattr(
        orch,
        "execute_discovery",
        lambda topic, plan: ResearchPackage(
            [{"source_id": "S1", "title": "Study", "url": "https://example.com", "content_status": "full"}],
            selection_bundle={"unique_selected_sources": [{"source_id": "S1", "title": "Study", "url": "https://example.com", "content_status": "full"}], "per_question_selection": {}},
            unique_selected_sources=[{"source_id": "S1", "title": "Study", "url": "https://example.com", "content_status": "full"}],
            retrieval_stats={"successes": 1},
        ),
    )
    monkeypatch.setattr(
        "search_agent.orchestrator.extract_research_evidence",
        lambda *a, **kw: {"all_findings": [], "per_question": {}, "statistics": {}},
    )
    monkeypatch.setattr(
        "search_agent.orchestrator.check_all_sufficiency",
        lambda *a, **kw: ([{"question_id": "Q1", "sufficient": True, "missing_requirements": [], "evidence_gaps": []}], []),
    )

    res = orch.execute_pipeline(
        topic="Unified synthesis test",
        research_plan={"questions": [{"id": "Q1", "question": "Q?"}]},
        evidence_output_path=str(tmp_path / "ev.json"),
        synthesize_report=True,
        html_report_path=str(tmp_path / "rep.html"),
    )
    assert len(summary_calls) == 0
    assert len(synth_calls) == 1
    assert "Unified summary text." in res["evidence_artifact"]["summary"]

