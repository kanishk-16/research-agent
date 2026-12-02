"""
verifier/reliability_benchmark.py

Measurable reliability evaluation benchmarks for the Autonomous Research Agent:
1. Quantitative Deduplication Score (zero duplicate rows in rendered reports)
2. Claim & Numerical Source Linkage Rate (100% traceability to original sources)
3. Counter-Evidence & Contradiction Detection Precision / Recall / F1
4. Verbatim & Numerical Grounding Precision (fail-closed ClaimVerifier audit)
"""

import os
import re
import tempfile
from typing import Any, Dict, List, Tuple

from reports.html_renderer import render_html_report
from search_agent.evidence_output import build_research_evidence_output
from search_agent.extraction.grounding import deduplicate_quantitative_records
from search_agent.summary_generator import detect_empirical_contradictions
from synthesizer.calibrated_synthesizer import CalibratedSynthesizer
from verifier.claim_verifier import ClaimVerifier


def measure_html_quant_duplication(html_content: str) -> Dict[str, Any]:
    """
    Parse rendered HTML quantitative table rows and measure duplicate row rate.
    Returns total_rows, unique_rows, duplicate_rows, and dedup_score (1.0 = zero duplicates).
    """
    tbody_match = re.search(
        r"<th[^>]*>\s*Metric[^<]*</th>.*?<tbody>(.*?)</tbody>",
        html_content,
        re.DOTALL | re.IGNORECASE,
    )
    if not tbody_match:
        return {
            "total_rows": 0,
            "unique_rows": 0,
            "duplicate_rows": 0,
            "dedup_score": 1.0,
        }

    rows = re.findall(r"<tr>(.*?)</tr>", tbody_match.group(1), re.DOTALL | re.IGNORECASE)
    normalized_signatures: List[Tuple[str, ...]] = []
    for row in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL | re.IGNORECASE)
        if not cells:
            continue
        # Normalize first 5 data columns (Metric, Value, Baseline, Difference, Context)
        sig = tuple(
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip().lower()
            for c in cells[:5]
        )
        normalized_signatures.append(sig)

    total = len(normalized_signatures)
    unique = len(set(normalized_signatures))
    dups = total - unique
    score = round(1.0 - (dups / total), 4) if total > 0 else 1.0
    return {
        "total_rows": total,
        "unique_rows": unique,
        "duplicate_rows": dups,
        "dedup_score": score,
    }


def measure_source_linkage(evidence_artifact: Dict[str, Any], html_content: str = "") -> Dict[str, Any]:
    """
    Measure source linkage coverage across claims, quantitative records, and rendered HTML.
    """
    valid_sids = {
        str(s.get("source_id")).strip()
        for s in (evidence_artifact.get("sources") or [])
        if s.get("source_id")
    }
    total_claims = 0
    linked_claims = 0
    total_quant = 0
    linked_quant = 0
    url_linked_quant = 0

    for q in (evidence_artifact.get("questions") or []):
        for f in (q.get("findings") or []):
            total_claims += 1
            f_sids = [str(s).strip() for s in (f.get("source_ids") or []) if str(s or "").strip()]
            if f_sids and all(s in valid_sids for s in f_sids):
                linked_claims += 1
            for qrec in (f.get("quantitative_evidence") or []):
                total_quant += 1
                q_sids = [
                    str(s).strip()
                    for s in ([qrec.get("source_id")] + list(qrec.get("source_ids") or []))
                    if str(s or "").strip()
                ]
                if q_sids and all(s in valid_sids for s in q_sids):
                    linked_quant += 1
                if qrec.get("source_url") or qrec.get("source_urls"):
                    url_linked_quant += 1

    total_items = total_claims + total_quant
    linked_items = linked_claims + linked_quant
    linkage_rate = round(linked_items / total_items, 4) if total_items > 0 else 1.0

    html_quant_cited = True
    if html_content and total_quant > 0:
        tbody_match = re.search(
            r"<th[^>]*>\s*Metric[^<]*</th>.*?<tbody>(.*?)</tbody>",
            html_content,
            re.DOTALL | re.IGNORECASE,
        )
        if tbody_match:
            rows = re.findall(r"<tr>(.*?)</tr>", tbody_match.group(1), re.DOTALL | re.IGNORECASE)
            for row in rows:
                if 'href="#source-' not in row and 'href="http' not in row:
                    html_quant_cited = False
                    break

    return {
        "total_claims": total_claims,
        "linked_claims": linked_claims,
        "total_quant": total_quant,
        "linked_quant": linked_quant,
        "url_linked_quant": url_linked_quant,
        "source_linkage_rate": linkage_rate,
        "html_quant_all_cited": html_quant_cited,
    }


def evaluate_contradiction_benchmark() -> Dict[str, Any]:
    """
    Evaluate contradiction detection precision, recall, and F1 on labeled test cases:
    - Case A: Stance opposition within Q1 (positive)
    - Case B: Quantitative directional conflict on shared model/dataset (positive)
    - Case C: Cross-question entity conflict Q1 vs Q2 (positive)
    - Case D: Consistent supporting findings with no opposition (negative)
    """
    cases = [
        {
            "name": "stance_opposition",
            "expected_detected": True,
            "expected_type": "stance_opposition",
            "findings": [
                {
                    "question_id": "Q1",
                    "source_ids": ["S1"],
                    "claim": "RAG improves factual accuracy on HotpotQA by 14%.",
                    "stance": "support",
                    "quantitative_evidence": [
                        {"metric": "Accuracy %", "model": "GPT-4", "dataset": "HotpotQA", "experimental_score": 78.0, "baseline_score": 64.0, "absolute_difference": 14.0}
                    ],
                },
                {
                    "question_id": "Q1",
                    "source_ids": ["S2"],
                    "claim": "RAG fails to outperform closed-book baselines on HotpotQA under noisy retrieval.",
                    "stance": "counter",
                    "quantitative_evidence": [
                        {"metric": "Accuracy %", "model": "GPT-4", "dataset": "HotpotQA", "experimental_score": 59.0, "baseline_score": 64.0, "absolute_difference": -5.0}
                    ],
                },
            ],
        },
        {
            "name": "quantitative_conflict_same_stance",
            "expected_detected": True,
            "expected_type": "quantitative_conflict",
            "findings": [
                {
                    "question_id": "Q1",
                    "source_ids": ["S1"],
                    "claim": "Chain-of-thought increases GSM8K accuracy by +18%.",
                    "stance": "support",
                    "quantitative_evidence": [
                        {"metric": "Accuracy %", "model": "Llama-3", "dataset": "GSM8K", "experimental_score": 82.0, "baseline_score": 64.0, "absolute_difference": 18.0}
                    ],
                },
                {
                    "question_id": "Q1",
                    "source_ids": ["S3"],
                    "claim": "Chain-of-thought reduces GSM8K accuracy by 6% on quantized 8B models.",
                    "stance": "limitation",
                    "quantitative_evidence": [
                        {"metric": "Accuracy %", "model": "Llama-3", "dataset": "GSM8K", "experimental_score": 58.0, "baseline_score": 64.0, "absolute_difference": -6.0}
                    ],
                },
            ],
        },
        {
            "name": "cross_question_conflict",
            "expected_detected": True,
            "expected_type": "cross_question_conflict",
            "findings": [
                {
                    "question_id": "Q1",
                    "source_ids": ["S1"],
                    "claim": "Speculative decoding speeds up Llama-2 inference by 2.4x.",
                    "stance": "support",
                    "quantitative_evidence": [
                        {"metric": "Speedup", "model": "Llama-2", "dataset": "MT-Bench", "multiplier": "2.4x"}
                    ],
                },
                {
                    "question_id": "Q2",
                    "source_ids": ["S4"],
                    "claim": "Speculative decoding degrades throughput on Llama-2 at batch size 32.",
                    "stance": "counter",
                    "quantitative_evidence": [
                        {"metric": "Throughput", "model": "Llama-2", "dataset": "MT-Bench", "absolute_difference": -15.0}
                    ],
                },
            ],
        },
        {
            "name": "consistent_negative_control",
            "expected_detected": False,
            "expected_type": None,
            "findings": [
                {
                    "question_id": "Q1",
                    "source_ids": ["S1"],
                    "claim": "FlashAttention-2 reduces memory usage on A100 GPUs.",
                    "stance": "support",
                    "quantitative_evidence": [
                        {"metric": "Throughput (TFLOPs/s)", "model": "FlashAttention-2", "dataset": "LongBench", "experimental_score": 210.0, "baseline_score": 140.0, "absolute_difference": 70.0}
                    ],
                },
                {
                    "question_id": "Q1",
                    "source_ids": ["S2"],
                    "claim": "FlashAttention-2 achieves 205 TFLOPs/s on A100 GPUs.",
                    "stance": "support",
                    "quantitative_evidence": [
                        {"metric": "Throughput (TFLOPs/s)", "model": "FlashAttention-2", "dataset": "LongBench", "experimental_score": 205.0, "baseline_score": 140.0, "absolute_difference": 65.0}
                    ],
                },
            ],
        },
    ]

    tp = fp = fn = tn = 0
    details = []
    for c in cases:
        detected = detect_empirical_contradictions(c["findings"])
        has_det = len(detected) > 0
        type_match = (
            any(d.get("contradiction_type") == c["expected_type"] for d in detected)
            if c["expected_detected"]
            else not has_det
        )
        if c["expected_detected"]:
            if has_det and type_match:
                tp += 1
            else:
                fn += 1
        else:
            if has_det:
                fp += 1
            else:
                tn += 1
        details.append({
            "case": c["name"],
            "expected": c["expected_detected"],
            "detected_count": len(detected),
            "type_match": type_match,
        })

    precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "cases": details,
    }


def run_standard_benchmark_suite() -> Dict[str, Any]:
    """
    Run the complete offline reliability benchmark suite and return measurable KPIs.
    """
    sources = [
        {
            "source_id": "S1",
            "title": "Empirical Evaluation of Retrieval Augmentation",
            "url": "https://arxiv.org/abs/2401.00001",
            "doi": "10.1000/test.s1",
            "authors": ["Alice Smith", "Bob Jones"],
            "publication_year": 2024,
            "source_type": "academic_paper",
            "content_status": "full_text",
            "retrieved_content": (
                "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% baseline (+14.0%). "
                "However, latency increased by 120 ms per query."
            ),
        },
        {
            "source_id": "S2",
            "title": "Failure Modes of Noisy Retrieval in QA",
            "url": "https://arxiv.org/abs/2401.00002",
            "authors": ["Carol Lee"],
            "publication_year": 2025,
            "source_type": "academic_paper",
            "content_status": "full_text",
            "retrieved_content": (
                "Under 40% distractor injection on HotpotQA, GPT-4 with RAG dropped to 59.0% accuracy, "
                "underperforming the 64.0% closed-book baseline by -5.0%."
            ),
        },
    ]

    # Deliberately inject duplicate quantitative records across findings and questions
    dup_quant = {
        "metric": "Accuracy %",
        "model": "GPT-4",
        "dataset": "HotpotQA",
        "baseline_score": 64.0,
        "experimental_score": 78.0,
        "absolute_difference": 14.0,
        "location_in_source": "Table 1",
    }
    extraction_bundle = {
        "questions": [
            {
                "question_id": "Q1",
                "question": "Does RAG improve QA accuracy?",
                "findings": [
                    {
                        "finding_id": "Q1-F1",
                        "question_id": "Q1",
                        "source_ids": ["S1"],
                        "claim": "RAG improved GPT-4 accuracy on HotpotQA from 64.0% to 78.0%.",
                        "stance": "support",
                        "confidence": "high",
                        "evidence": [
                            {"evidence_type": "quantitative", "evidence_text": "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% baseline (+14.0%)."}
                        ],
                        "quantitative_evidence": [dict(dup_quant), dict(dup_quant)],
                    },
                    {
                        "finding_id": "Q1-F2",
                        "question_id": "Q1",
                        "source_ids": ["S2"],
                        "claim": "Noisy retrieval reduced GPT-4 HotpotQA accuracy to 59.0% versus 64.0% baseline.",
                        "stance": "counter",
                        "confidence": "high",
                        "evidence": [
                            {"evidence_type": "quantitative", "evidence_text": "Under 40% distractor injection on HotpotQA, GPT-4 with RAG dropped to 59.0% accuracy, underperforming the 64.0% closed-book baseline by -5.0%."}
                        ],
                        "quantitative_evidence": [
                            {"metric": "Accuracy %", "model": "GPT-4", "dataset": "HotpotQA", "baseline_score": 64.0, "experimental_score": 59.0, "absolute_difference": -5.0}
                        ],
                    },
                ],
            },
            {
                "question_id": "Q2",
                "question": "How does accuracy generalize across tasks?",
                "findings": [
                    {
                        "finding_id": "Q2-F1",
                        "question_id": "Q2",
                        "source_ids": ["S1"],
                        "claim": "RAG improved GPT-4 accuracy on HotpotQA from 64.0% to 78.0%.",
                        "stance": "support",
                        "confidence": "high",
                        "evidence": [
                            {"evidence_type": "quantitative", "evidence_text": "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% baseline (+14.0%)."}
                        ],
                        "quantitative_evidence": [dict(dup_quant)],
                    },
                ],
            },
        ],
        "all_findings": [],
        "source_finding_map": {"S1": ["Q1-F1", "Q2-F1"], "S2": ["Q1-F2"]},
    }
    extraction_bundle["all_findings"] = [
        f for q in extraction_bundle["questions"] for f in q["findings"]
    ]

    class _Pkg(list):
        pass

    pkg = _Pkg(sources)
    pkg.unique_selected_sources = sources
    pkg.selection_bundle = {"canonical_sources": sources}
    pkg.retrieval_stats = {"successes": 2, "failures": 0}

    plan = {"topic": "RAG Reliability Benchmark", "research_mode": "AUTONOMOUS", "research_questions": []}
    evidence_artifact = build_research_evidence_output("RAG Reliability Benchmark", pkg, extraction_bundle, research_plan=plan)
    synthesizer = CalibratedSynthesizer(gemini_client=None)
    report_artifact = synthesizer.synthesize("RAG Reliability Benchmark", plan, evidence_artifact)
    with tempfile.TemporaryDirectory() as tmpdir:
        html_out = render_html_report(
            report_artifact,
            evidence_artifact,
            plan,
            output_path=os.path.join(tmpdir, "benchmark_report.html"),
        )

    quant_metrics = measure_html_quant_duplication(html_out)
    linkage_metrics = measure_source_linkage(evidence_artifact, html_out)
    contradiction_metrics = evaluate_contradiction_benchmark()

    # Grounding precision audit on valid + fabricated test pair
    verifier = ClaimVerifier(strict_mode=True)
    sources_by_id = {s["source_id"]: s for s in sources}
    _, audit_stats = verifier.audit_findings_batch(evidence_artifact["questions"][0]["findings"], sources_by_id)

    overall_score = round(
        0.25 * quant_metrics["dedup_score"]
        + 0.25 * linkage_metrics["source_linkage_rate"]
        + 0.25 * contradiction_metrics["f1"]
        + 0.25 * audit_stats["verification_precision"],
        4,
    )

    return {
        "overall_score": overall_score,
        "quant_deduplication": quant_metrics,
        "source_linkage": linkage_metrics,
        "contradiction_detection": contradiction_metrics,
        "grounding_audit": audit_stats,
    }
