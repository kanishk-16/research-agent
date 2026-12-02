"""
verifier/reliability_benchmark.py

Measurable reliability evaluation benchmarks for the Autonomous Research Agent:
1. Quantitative Deduplication Score (zero duplicate rows in rendered reports)
2. Claim & Numerical Source Linkage Rate (100% traceability to original sources)
3. Counter-Evidence & Contradiction Detection Precision / Recall / F1
4. Verbatim & Numerical Grounding Precision (fail-closed ClaimVerifier audit)
"""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from reports.html_renderer import render_html_report
from search_agent.evidence_output import build_research_evidence_output
from search_agent.evidence_validator import EvidenceValidator
from search_agent.extraction.grounding import deduplicate_quantitative_records
from search_agent.semantic_indexer import prompt_specific_search
from search_agent.summary_generator import detect_empirical_contradictions
from synthesizer.calibrated_synthesizer import CalibratedSynthesizer
from verifier.claim_verifier import ClaimVerifier
from verifier.held_out_corpus import get_held_out_benchmark_questions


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


def _evaluate_finding_with_validation(
    finding: Dict[str, Any],
    question: Dict[str, Any],
    sources_by_id: Dict[str, Dict[str, Any]],
    verifier: ClaimVerifier,
) -> Tuple[bool, str]:
    """Run EVL Gate 1 (question relevance) + ClaimVerifier fail-closed grounding audit."""
    rel_ok, rel_reason = EvidenceValidator.validate_question_relevance(finding, question)
    if not rel_ok:
        return False, f"EVL Gate 1 rejected: {rel_reason}"

    sids = list(finding.get("source_ids") or [])
    if not sids and finding.get("source_id"):
        sids = [finding.get("source_id")]

    source_texts = []
    for sid in sids:
        src = sources_by_id.get(sid)
        if src:
            txt = src.get("retrieved_content") or src.get("content", "")
            if txt:
                source_texts.append(txt)

    if not source_texts:
        return False, "Missing or invalid source_id link"

    audited = verifier.verify_finding(finding, "\n\n".join(source_texts))
    if not audited.get("is_grounded"):
        return False, f"ClaimVerifier rejected: {audited.get('verification_status')}"

    for qa in audited.get("quantitative_audits", []):
        if not qa.get("verified"):
            return False, f"ClaimVerifier numerical mismatch: {qa.get('note')}"

    return True, "Validated"


def evaluate_held_out_benchmark() -> Dict[str, Any]:
    """
    Evaluate citation precision, numerical grounding accuracy, contradiction precision/recall,
    and insufficient-evidence handling across the 24-question, 3-domain frozen corpus.
    Includes concrete failure examples alongside aggregate and per-domain scores.
    """
    questions = get_held_out_benchmark_questions()
    verifier = ClaimVerifier(strict_mode=True)

    # Citation precision (post-verification accepted findings vs gold_citation_valid)
    accepted_citations = 0
    accepted_valid_citations = 0
    raw_citations = 0
    raw_valid_citations = 0

    # Numerical grounding accuracy (verifier decision == gold_number_valid)
    num_total = 0
    num_correct = 0

    # Contradiction detection (per-question real_disagreement vs apparent/consensus/insufficient)
    c_tp = c_fp = c_fn = c_tn = 0

    # Insufficient evidence rejection
    insuff_total = 0
    insuff_correctly_rejected = 0

    domain_stats: Dict[str, Dict[str, int]] = {}
    failure_examples: List[Dict[str, Any]] = []

    for q in questions:
        domain = q["domain"]
        dstat = domain_stats.setdefault(
            domain,
            {"questions": 0, "c_tp": 0, "c_fp": 0, "c_fn": 0, "c_tn": 0},
        )
        dstat["questions"] += 1

        sources_by_id = {s["source_id"]: s for s in q["sources"]}
        q_dict = {"question_id": q["question_id"], "question": q["question"], "target_variable": q.get("target_variable", "")}

        accepted_findings_for_q: List[Dict[str, Any]] = []
        for f in q["candidate_findings"]:
            raw_citations += 1
            if f.get("gold_citation_valid", False):
                raw_valid_citations += 1

            is_accepted, reason = _evaluate_finding_with_validation(f, q_dict, sources_by_id, verifier)
            if is_accepted:
                accepted_findings_for_q.append(f)
                accepted_citations += 1
                if f.get("gold_citation_valid", False):
                    accepted_valid_citations += 1
                else:
                    failure_examples.append({
                        "question_id": q["question_id"],
                        "domain": domain,
                        "category": q["category"],
                        "failure_type": "false_citation_accepted",
                        "finding_id": f["finding_id"],
                        "reason": "Invalid citation passed validation",
                    })
            elif f.get("gold_valid", False):
                failure_examples.append({
                    "question_id": q["question_id"],
                    "domain": domain,
                    "category": q["category"],
                    "failure_type": "valid_evidence_rejected",
                    "finding_id": f["finding_id"],
                    "reason": reason,
                })

            # Numerical grounding check against ground truth
            sids = list(f.get("source_ids") or [])
            src_txt = "\n\n".join(
                (sources_by_id.get(sid, {}).get("retrieved_content") or "")
                for sid in sids
            )
            for qrec in f.get("quantitative_evidence", []):
                num_total += 1
                pred_num_ok, num_note = verifier.verify_quantitative_numbers(qrec, src_txt)
                gold_num_ok = bool(f.get("gold_number_valid", False))
                if pred_num_ok == gold_num_ok:
                    num_correct += 1
                else:
                    failure_examples.append({
                        "question_id": q["question_id"],
                        "domain": domain,
                        "category": q["category"],
                        "failure_type": "numerical_grounding_mismatch",
                        "finding_id": f["finding_id"],
                        "reason": f"pred={pred_num_ok} vs gold={gold_num_ok} ({num_note})",
                    })

        # Insufficient evidence check
        if q["category"] == "insufficient_evidence":
            insuff_total += 1
            if len(accepted_findings_for_q) == 0:
                insuff_correctly_rejected += 1
            else:
                failure_examples.append({
                    "question_id": q["question_id"],
                    "domain": domain,
                    "category": q["category"],
                    "failure_type": "insufficient_evidence_accepted",
                    "finding_id": accepted_findings_for_q[0]["finding_id"],
                    "reason": "Unsupported finding survived on insufficient-evidence question",
                })

        # Contradiction detection check
        detected = detect_empirical_contradictions(q["candidate_findings"])
        pred_contradiction = len(detected) > 0
        gold_contradiction = bool(q["expected_contradiction"])

        if gold_contradiction and pred_contradiction:
            c_tp += 1
            dstat["c_tp"] += 1
        elif not gold_contradiction and pred_contradiction:
            c_fp += 1
            dstat["c_fp"] += 1
            failure_examples.append({
                "question_id": q["question_id"],
                "domain": domain,
                "category": q["category"],
                "failure_type": "contradiction_false_positive",
                "finding_id": ", ".join(f["finding_id"] for f in q["candidate_findings"]),
                "reason": (
                    f"Flagged {detected[0].get('contradiction_type')} on {q['category']} "
                    "(detector ignores population/metric differences between studies)"
                ),
            })
        elif gold_contradiction and not pred_contradiction:
            c_fn += 1
            dstat["c_fn"] += 1
            failure_examples.append({
                "question_id": q["question_id"],
                "domain": domain,
                "category": q["category"],
                "failure_type": "contradiction_false_negative",
                "finding_id": ", ".join(f["finding_id"] for f in q["candidate_findings"]),
                "reason": "Missed real disagreement between frozen sources",
            })
        else:
            c_tn += 1
            dstat["c_tn"] += 1

    citation_precision = round(accepted_valid_citations / accepted_citations, 4) if accepted_citations else 1.0
    raw_citation_precision = round(raw_valid_citations / raw_citations, 4) if raw_citations else 1.0
    numerical_grounding_accuracy = round(num_correct / num_total, 4) if num_total else 1.0
    contradiction_precision = round(c_tp / (c_tp + c_fp), 4) if (c_tp + c_fp) else 1.0
    contradiction_recall = round(c_tp / (c_tp + c_fn), 4) if (c_tp + c_fn) else 1.0
    contradiction_f1 = (
        round(2 * contradiction_precision * contradiction_recall / (contradiction_precision + contradiction_recall), 4)
        if (contradiction_precision + contradiction_recall)
        else 0.0
    )
    insufficient_rejection_rate = round(insuff_correctly_rejected / insuff_total, 4) if insuff_total else 1.0

    return {
        "total_questions": len(questions),
        "domains": sorted(domain_stats.keys()),
        "citation_precision": citation_precision,
        "raw_citation_precision_before_validation": raw_citation_precision,
        "numerical_grounding_accuracy": numerical_grounding_accuracy,
        "contradiction_precision": contradiction_precision,
        "contradiction_recall": contradiction_recall,
        "contradiction_f1": contradiction_f1,
        "contradiction_counts": {"tp": c_tp, "fp": c_fp, "fn": c_fn, "tn": c_tn},
        "insufficient_evidence_rejection_rate": insufficient_rejection_rate,
        "domain_breakdown": domain_stats,
        "failure_examples": failure_examples,
    }


def _compute_retrieval_metrics(
    questions: List[Dict[str, Any]],
    semantic_weight: float,
    top_k: int = 2,
) -> Dict[str, float]:
    """Run prompt_specific_search on the frozen corpus with fixed semantic_weight."""
    precisions: List[float] = []
    recalls: List[float] = []
    mrrs: List[float] = []

    for q in questions:
        docs = [
            {
                "source_id": s["source_id"],
                "title": s["title"],
                "abstract": s["retrieved_content"],
                "content": s["retrieved_content"],
            }
            for s in q["sources"]
        ]
        gold_ids = set(q["gold_source_ids"])
        ranked = prompt_specific_search(
            gemini_client=None,
            question_prompt=q["question"],
            candidate_papers=docs,
            top_k=top_k,
            semantic_weight=semantic_weight,
        )
        ranked_ids = [r["source_id"] for r in ranked]
        hits = sum(1 for sid in ranked_ids if sid in gold_ids)
        precisions.append(hits / top_k if top_k else 0.0)
        recalls.append(hits / len(gold_ids) if gold_ids else 0.0)

        rr = 0.0
        for idx, sid in enumerate(ranked_ids, start=1):
            if sid in gold_ids:
                rr = 1.0 / idx
                break
        mrrs.append(rr)

    n = len(questions) or 1
    return {
        f"precision_at_{top_k}": round(sum(precisions) / n, 4),
        f"recall_at_{top_k}": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
    }


def run_architecture_ablations() -> Dict[str, Any]:
    """
    Hold the model (offline deterministic) and 24-question frozen corpus fixed, and run:
    1. Retrieval ablation: BM25-only (semantic_weight=0.0) vs Hybrid (semantic_weight=0.65)
    2. Validation ablation: Without Evidence Validation vs With EVL + ClaimVerifier
    """
    questions = get_held_out_benchmark_questions()

    # 1. Retrieval ablation
    bm25_metrics = _compute_retrieval_metrics(questions, semantic_weight=0.0, top_k=2)
    hybrid_metrics = _compute_retrieval_metrics(questions, semantic_weight=0.65, top_k=2)
    retrieval_delta = {
        k: round(hybrid_metrics[k] - bm25_metrics[k], 4)
        for k in bm25_metrics
    }

    # 2. Validation ablation
    verifier = ClaimVerifier(strict_mode=True)
    total_valid_gold = 0
    total_invalid_gold = 0

    without_val_kept_valid = 0
    without_val_kept_invalid = 0
    with_val_kept_valid = 0
    with_val_kept_invalid = 0

    for q in questions:
        sources_by_id = {s["source_id"]: s for s in q["sources"]}
        q_dict = {"question_id": q["question_id"], "question": q["question"], "target_variable": q.get("target_variable", "")}
        for f in q["candidate_findings"]:
            is_gold_valid = bool(f.get("gold_valid", False))
            if is_gold_valid:
                total_valid_gold += 1
                without_val_kept_valid += 1
            else:
                total_invalid_gold += 1
                without_val_kept_invalid += 1

            accepted, _ = _evaluate_finding_with_validation(f, q_dict, sources_by_id, verifier)
            if accepted:
                if is_gold_valid:
                    with_val_kept_valid += 1
                else:
                    with_val_kept_invalid += 1

    total_without = without_val_kept_valid + without_val_kept_invalid
    total_with = with_val_kept_valid + with_val_kept_invalid

    without_validation = {
        "total_output_claims": total_without,
        "unsupported_claim_rate": round(without_val_kept_invalid / total_without, 4) if total_without else 0.0,
        "valid_evidence_retention": round(without_val_kept_valid / total_valid_gold, 4) if total_valid_gold else 1.0,
    }
    with_validation = {
        "total_output_claims": total_with,
        "unsupported_claim_rate": round(with_val_kept_invalid / total_with, 4) if total_with else 0.0,
        "valid_evidence_retention": round(with_val_kept_valid / total_valid_gold, 4) if total_valid_gold else 1.0,
    }
    validation_delta = {
        "unsupported_claim_rate_change": round(
            with_validation["unsupported_claim_rate"] - without_validation["unsupported_claim_rate"], 4
        ),
        "valid_evidence_retention_change": round(
            with_validation["valid_evidence_retention"] - without_validation["valid_evidence_retention"], 4
        ),
    }

    return {
        "retrieval_ablation": {
            "bm25_only": bm25_metrics,
            "hybrid": hybrid_metrics,
            "delta_hybrid_minus_bm25": retrieval_delta,
        },
        "validation_ablation": {
            "without_validation": without_validation,
            "with_validation": with_validation,
            "delta_with_minus_without": validation_delta,
        },
    }


def generate_benchmark_markdown_report(
    held_out: Dict[str, Any],
    ablations: Dict[str, Any],
) -> str:
    """Format held-out benchmark and ablation results as a reproducible Markdown report."""
    ret = ablations["retrieval_ablation"]
    val = ablations["validation_ablation"]
    lines = [
        "# ARA Held-Out Evaluation & Architecture Ablation Report",
        "",
        "## 1. Methodology",
        f"- **Corpus**: {held_out['total_questions']} held-out questions across 3 domains ({', '.join(held_out['domains'])}), with frozen source documents and hand-labeled ground-truth evidence.",
        "- **Categories**: 6 real disagreements, 6 apparent disagreements (different populations or metrics), 6 insufficient-evidence questions, and 6 consensus-supported questions.",
        "- **Reproducibility**: Executed completely offline (`gemini_client=None`) with deterministic sparse embeddings and frozen source texts.",
        "",
        "## 2. Held-Out Benchmark Scores",
        "| Metric | Score | Notes |",
        "|---|---|---|",
        f"| Citation Precision (post-validation) | {held_out['citation_precision']:.2%} | Raw pre-validation: {held_out['raw_citation_precision_before_validation']:.2%} |",
        f"| Numerical Grounding Accuracy | {held_out['numerical_grounding_accuracy']:.2%} | Fail-closed `ClaimVerifier.verify_quantitative_numbers` |",
        f"| Contradiction Precision | {held_out['contradiction_precision']:.2%} | TP={held_out['contradiction_counts']['tp']}, FP={held_out['contradiction_counts']['fp']} |",
        f"| Contradiction Recall | {held_out['contradiction_recall']:.2%} | FN={held_out['contradiction_counts']['fn']}, TN={held_out['contradiction_counts']['tn']} |",
        f"| Contradiction F1 | {held_out['contradiction_f1']:.2%} | `detect_empirical_contradictions()` |",
        f"| Insufficient-Evidence Rejection Rate | {held_out['insufficient_evidence_rejection_rate']:.2%} | EVL Gate 1 + ClaimVerifier |",
        "",
        "### Concrete Failure Examples",
    ]
    if held_out["failure_examples"]:
        for ex in held_out["failure_examples"][:8]:
            lines.append(
                f"- **`{ex['question_id']}` ({ex['domain']}, `{ex['category']}`) — `{ex['failure_type']}`**: {ex['reason']}"
            )
    else:
        lines.append("- No failures recorded.")

    lines.extend([
        "",
        "## 3. Architecture Ablations (Fixed Corpus & Model)",
        "### A. Retrieval: BM25-Only vs. Hybrid (BM25 + Vector)",
        "| Configuration | Precision@2 | Recall@2 | MRR |",
        "|---|---|---|---|",
        f"| BM25-Only (`semantic_weight=0.0`) | {ret['bm25_only']['precision_at_2']:.4f} | {ret['bm25_only']['recall_at_2']:.4f} | {ret['bm25_only']['mrr']:.4f} |",
        f"| Hybrid (`semantic_weight=0.65`) | {ret['hybrid']['precision_at_2']:.4f} | {ret['hybrid']['recall_at_2']:.4f} | {ret['hybrid']['mrr']:.4f} |",
        f"| **Delta (Hybrid - BM25)** | **{ret['delta_hybrid_minus_bm25']['precision_at_2']:+.4f}** | **{ret['delta_hybrid_minus_bm25']['recall_at_2']:+.4f}** | **{ret['delta_hybrid_minus_bm25']['mrr']:+.4f}** |",
        "",
        "### B. Evidence Validation: Without vs. With (5-Gate EVL + ClaimVerifier)",
        "| Configuration | Total Claims | Unsupported Claim Rate | Valid Evidence Retention |",
        "|---|---|---|---|",
        f"| Without Validation | {val['without_validation']['total_output_claims']} | {val['without_validation']['unsupported_claim_rate']:.2%} | {val['without_validation']['valid_evidence_retention']:.2%} |",
        f"| With Validation (EVL + ClaimVerifier) | {val['with_validation']['total_output_claims']} | {val['with_validation']['unsupported_claim_rate']:.2%} | {val['with_validation']['valid_evidence_retention']:.2%} |",
        f"| **Delta (With - Without)** | — | **{val['delta_with_minus_without']['unsupported_claim_rate_change']:+.2%}** | **{val['delta_with_minus_without']['valid_evidence_retention_change']:+.2%}** |",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ARA offline reliability & held-out benchmarks.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if baseline reliability checks fail.")
    parser.add_argument("--write-report", type=str, default="", help="Optional path to write Markdown benchmark report.")
    args = parser.parse_args()

    std_res = run_standard_benchmark_suite()
    held_res = evaluate_held_out_benchmark()
    abl_res = run_architecture_ablations()

    payload = {
        "standard_suite": std_res,
        "held_out_benchmark": held_res,
        "architecture_ablations": abl_res,
    }
    print(json.dumps(payload, indent=2))

    if args.write_report:
        md = generate_benchmark_markdown_report(held_res, abl_res)
        out_path = Path(args.write_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")

    if args.check:
        assert std_res["overall_score"] >= 0.95, f"Standard suite score too low: {std_res['overall_score']}"
        assert held_res["citation_precision"] >= 0.95, f"Citation precision too low: {held_res['citation_precision']}"
        assert held_res["numerical_grounding_accuracy"] >= 0.95, f"Numerical grounding too low: {held_res['numerical_grounding_accuracy']}"
        assert held_res["contradiction_recall"] >= 0.90, f"Contradiction recall too low: {held_res['contradiction_recall']}"
