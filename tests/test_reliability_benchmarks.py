"""
tests/test_reliability_benchmarks.py

Tests and measurable benchmarks for:
1. Quantitative evidence deduplication (extraction, synthesizer, HTML report)
2. End-to-end claim & numerical source linkage
3. Counter-evidence retrieval & contradiction analysis
4. Measurable reliability benchmark KPIs
"""

from reports.html_renderer import render_html_report
from search_agent.evidence_output import build_research_evidence_output
from search_agent.extraction.grounding import deduplicate_quantitative_records
from search_agent.query_generator import fallback_search_queries
from search_agent.summary_generator import detect_empirical_contradictions
from synthesizer.calibrated_synthesizer import CalibratedSynthesizer
from verifier.claim_verifier import ClaimVerifier
from verifier.reliability_benchmark import (
    evaluate_contradiction_benchmark,
    evaluate_held_out_benchmark,
    generate_benchmark_markdown_report,
    measure_html_quant_duplication,
    measure_source_linkage,
    run_architecture_ablations,
    run_standard_benchmark_suite,
)


def test_deduplicate_quantitative_records_merges_sources_and_keeps_richest():
    records = [
        {
            "metric": "Accuracy %",
            "experimental_score": 88.5,
            "baseline_score": 80.0,
            "source_id": "S1",
        },
        {
            "metric": "  accuracy % ",
            "experimental_score": 88.5,
            "baseline_score": 80.0,
            "model": "GPT-4",
            "dataset": "MMLU",
            "source_id": "S1",
            "source_url": "https://doi.org/10.1000/s1",
        },
        {
            "metric": "Accuracy %",
            "experimental_score": 88.5,
            "baseline_score": 80.0,
            "model": "GPT-4",
            "dataset": "MMLU",
            "source_id": "S2",
            "source_url": "https://doi.org/10.1000/s2",
        },
    ]
    deduped = deduplicate_quantitative_records(records)
    assert len(deduped) == 1
    assert deduped[0]["model"] == "GPT-4"
    assert deduped[0]["source_ids"] == ["S1", "S2"]
    assert deduped[0]["source_urls"] == ["https://doi.org/10.1000/s1", "https://doi.org/10.1000/s2"]


def test_html_renderer_deduplicates_quantitative_table_and_preserves_source_links(tmp_path):
    qrec = {
        "metric": "Exact Match %",
        "model": "Llama-3",
        "dataset": "NQ",
        "baseline_score": 40.0,
        "experimental_score": 52.0,
        "absolute_difference": 12.0,
    }
    evidence = {
        "topic": "Deduplication Test",
        "sources": [
            {"source_id": "S1", "title": "Paper One", "doi": "10.1000/p1", "authors": ["A. Author"], "publication_year": 2024},
            {"source_id": "S2", "title": "Paper Two", "url": "https://arxiv.org/abs/2402.00001", "authors": ["B. Author"], "publication_year": 2025},
        ],
        "questions": [
            {
                "question_id": "Q1",
                "question": "What is EM?",
                "findings": [
                    {"finding_id": "Q1-F1", "source_ids": ["S1"], "claim": "EM is 52%.", "stance": "support", "quantitative_evidence": [dict(qrec)]},
                    {"finding_id": "Q1-F2", "source_ids": ["S2"], "claim": "EM reached 52%.", "stance": "support", "quantitative_evidence": [dict(qrec)]},
                ],
            }
        ],
        "contradictions": [],
        "evidence_gaps": [],
        "sufficiency_evaluation": [],
        "statistics": {},
    }
    report = {"epistemic_calibration": {"confidence_score": 0.85, "confidence_tier": "HIGH"}, "report_markdown": ""}
    html_out = render_html_report(
        report,
        evidence,
        {"topic": "Deduplication Test"},
        output_path=str(tmp_path / "dedup_report.html"),
    )
    dup_metrics = measure_html_quant_duplication(html_out)
    assert dup_metrics["total_rows"] == 1
    assert dup_metrics["duplicate_rows"] == 0
    assert dup_metrics["dedup_score"] == 1.0
    assert "#source-1" in html_out
    assert "#source-2" in html_out


def test_evidence_output_enforces_source_links_on_claims_and_numbers():
    sources = [
        {"source_id": "S1", "title": "Paper 1", "doi": "10.1000/abc", "url": "https://example.org/1"},
    ]

    class _Pkg(list):
        pass

    pkg = _Pkg(sources)
    pkg.unique_selected_sources = sources
    pkg.selection_bundle = {"canonical_sources": sources}
    pkg.retrieval_stats = {"successes": 1, "failures": 0}

    bundle = {
        "questions": [
            {
                "question_id": "Q1",
                "question": "Q1",
                "findings": [
                    {
                        "finding_id": "Q1-F1",
                        "question_id": "Q1",
                        "source_ids": ["S1"],
                        "claim": "Latency dropped by 30 ms.",
                        "stance": "support",
                        "evidence": [{"evidence_type": "quantitative", "evidence_text": "Latency dropped by 30 ms."}],
                        "quantitative_evidence": [{"metric": "Latency (ms)", "experimental_score": 30.0}],
                    }
                ],
            }
        ],
        "all_findings": [],
        "source_finding_map": {"S1": ["Q1-F1"]},
    }
    bundle["all_findings"] = list(bundle["questions"][0]["findings"])

    out = build_research_evidence_output("Topic", pkg, bundle)
    finding = out["questions"][0]["findings"][0]
    assert finding["source_urls"] == ["https://doi.org/10.1000/abc"]
    assert finding["evidence"][0]["source_id"] == "S1"
    assert finding["evidence"][0]["source_url"] == "https://doi.org/10.1000/abc"
    assert finding["quantitative_evidence"][0]["source_id"] == "S1"
    assert finding["quantitative_evidence"][0]["source_url"] == "https://doi.org/10.1000/abc"
    assert out["statistics"]["source_linkage_rate"] == 1.0


def test_claim_verifier_audits_source_ids_and_quantitative_numbers():
    verifier = ClaimVerifier(strict_mode=True)
    sources_by_id = {
        "S1": {"source_id": "S1", "retrieved_content": "Our model achieved 91.5% accuracy compared to 84.0% baseline."}
    }
    valid_finding = {
        "source_ids": ["S1"],
        "claim": "Accuracy improved to 91.5%.",
        "evidence": [{"evidence_text": "Our model achieved 91.5% accuracy compared to 84.0% baseline."}],
        "quantitative_evidence": [{"metric": "Accuracy %", "experimental_score": 91.5, "baseline_score": 84.0}],
    }
    fabricated_finding = {
        "source_ids": ["S1"],
        "claim": "Accuracy reached 99.9%.",
        "evidence": [{"evidence_text": "Accuracy reached 99.9% on all benchmarks."}],
        "quantitative_evidence": [{"metric": "Accuracy %", "experimental_score": 99.9}],
    }
    audited, stats = verifier.audit_findings_batch([valid_finding, fabricated_finding], sources_by_id)
    assert audited[0]["is_grounded"] is True
    assert audited[0]["verified_quantitative_count"] == 1
    assert audited[1]["is_grounded"] is False
    assert audited[1]["verified_quantitative_count"] == 0
    assert stats["source_linkage_rate"] == 1.0
    assert stats["verification_precision"] == 0.5


def test_fallback_counter_queries_target_failures_and_refutations():
    queries = fallback_search_queries({"id": "Q1", "question": "Does X improve Y?", "requires_counter_evidence": True})
    counter_qs = [q for q in queries if q["query_type"] == "counter"]
    assert len(counter_qs) == 1
    assert "negative results" in counter_qs[0]["query_text"]
    assert "baseline outperforms" in counter_qs[0]["query_text"]


def test_contradiction_benchmark_f1():
    metrics = evaluate_contradiction_benchmark()
    assert metrics["precision"] >= 0.90
    assert metrics["recall"] >= 0.90
    assert metrics["f1"] >= 0.90


def test_standard_reliability_benchmark_suite():
    results = run_standard_benchmark_suite()
    assert results["quant_deduplication"]["dedup_score"] == 1.0
    assert results["quant_deduplication"]["duplicate_rows"] == 0
    assert results["source_linkage"]["source_linkage_rate"] == 1.0
    assert results["source_linkage"]["html_quant_all_cited"] is True
    assert results["contradiction_detection"]["f1"] >= 0.90
    assert results["grounding_audit"]["verification_precision"] == 1.0
    assert results["overall_score"] >= 0.95


def test_held_out_benchmark_and_ablations():
    held_out = evaluate_held_out_benchmark()
    assert held_out["total_questions"] == 24
    assert len(held_out["domains"]) == 3
    assert held_out["citation_precision"] >= 0.95
    assert held_out["numerical_grounding_accuracy"] >= 0.95
    assert held_out["contradiction_recall"] >= 0.90
    assert len(held_out["failure_examples"]) > 0

    ablations = run_architecture_ablations()
    ret = ablations["retrieval_ablation"]
    assert ret["hybrid"]["mrr"] >= ret["bm25_only"]["mrr"]
    val = ablations["validation_ablation"]
    assert val["with_validation"]["unsupported_claim_rate"] < val["without_validation"]["unsupported_claim_rate"]

    md = generate_benchmark_markdown_report(held_out, ablations)
    assert "Held-Out Benchmark Scores" in md
    assert "BM25-Only" in md
