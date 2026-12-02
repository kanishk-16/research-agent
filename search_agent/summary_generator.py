"""
search_agent.summary_generator

Phase 2 - Step 11: Research Summary Generation
Generates a grounded, evidence-backed research summary from the retrieved
sources and extracted findings using Gemini.
"""

from typing import Any, Dict, List, Optional

from .latency_profiler import measure_op, record_counter


DEFAULT_MODEL = "gemini-3.5-flash"


def _format_claim_with_sources(finding: Dict[str, Any]) -> str:
    claim = str(finding.get("claim", "")).strip()
    sids = [str(s).strip() for s in (finding.get("source_ids") or []) if str(s or "").strip()]
    if sids and not any(f"[{sid}]" in claim for sid in sids):
        return f"{claim} [{', '.join(sids)}]"
    return claim


def _collect_finding_sids(findings: List[Dict[str, Any]]) -> List[str]:
    sids: List[str] = []
    for f in findings:
        for s in (f.get("source_ids") or []):
            s_clean = str(s).strip()
            if s_clean and s_clean not in sids:
                sids.append(s_clean)
    return sids


def detect_empirical_contradictions(all_findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect empirical tensions or contradictions across findings along specific dimensions:
    1. Stance opposition within a sub-question (support vs counter/mixed).
    2. Quantitative conflicts (opposing effect directions or >=20% divergence on same metric/context).
    3. Cross-question stance conflicts sharing the same model or dataset.
    """
    contradictions: List[Dict[str, Any]] = []
    findings_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for f in all_findings:
        qid = f.get("question_id", "GENERAL")
        findings_by_qid.setdefault(qid, []).append(f)

    # 1. Within-question stance opposition
    for qid, f_list in findings_by_qid.items():
        supports = [f for f in f_list if f.get("stance") == "support"]
        counters = [f for f in f_list if f.get("stance") in ("counter", "mixed")]

        if supports and counters:
            supp_models = set()
            supp_datasets = set()
            supp_tasks = set()
            count_models = set()
            count_datasets = set()
            count_tasks = set()

            for s in supports:
                for q in s.get("quantitative_evidence", []):
                    if q.get("model"): supp_models.add(str(q["model"]))
                    if q.get("dataset"): supp_datasets.add(str(q["dataset"]))
                    if q.get("task"): supp_tasks.add(str(q["task"]))

            for c in counters:
                for q in c.get("quantitative_evidence", []):
                    if q.get("model"): count_models.add(str(q["model"]))
                    if q.get("dataset"): count_datasets.add(str(q["dataset"]))
                    if q.get("task"): count_tasks.add(str(q["task"]))

            dim_conflicts = []
            if supp_datasets and count_datasets:
                dim_conflicts.append(f"benchmarks (support: {', '.join(sorted(supp_datasets)[:3])} vs counter: {', '.join(sorted(count_datasets)[:3])})")
            if supp_models and count_models:
                dim_conflicts.append(f"models (support: {', '.join(sorted(supp_models)[:3])} vs counter: {', '.join(sorted(count_models)[:3])})")
            if supp_tasks and count_tasks:
                dim_conflicts.append(f"tasks (support: {', '.join(sorted(supp_tasks)[:3])} vs counter: {', '.join(sorted(count_tasks)[:3])})")

            dim_desc = f" along {'; '.join(dim_conflicts)}" if dim_conflicts else ""
            shared_dims = (
                ({m.lower() for m in supp_models} & {m.lower() for m in count_models})
                | ({d.lower() for d in supp_datasets} & {d.lower() for d in count_datasets})
                | ({t.lower() for t in supp_tasks} & {t.lower() for t in count_tasks})
            )
            severity = "high" if (shared_dims or len(counters) >= len(supports)) else "moderate"

            contradictions.append({
                "question_id": qid,
                "contradiction_type": "stance_opposition",
                "severity": severity,
                "support_source_ids": _collect_finding_sids(supports),
                "counter_source_ids": _collect_finding_sids(counters),
                "support_claims": [_format_claim_with_sources(s) for s in supports[:3]],
                "counter_claims": [_format_claim_with_sources(c) for c in counters[:3]],
                "dimensions": {
                    "support_datasets": sorted(supp_datasets),
                    "counter_datasets": sorted(count_datasets),
                    "support_models": sorted(supp_models),
                    "counter_models": sorted(count_models),
                    "support_tasks": sorted(supp_tasks),
                    "counter_tasks": sorted(count_tasks),
                },
                "description": (
                    f"Question {qid} exhibits empirical tension between {len(supports)} supporting finding(s) "
                    f"and {len(counters)} counter/mixed finding(s){dim_desc}."
                )
            })

    # 2. Quantitative directional / magnitude conflicts across distinct sources
    quant_entries = []
    for f in all_findings:
        f_sids = tuple(sorted(str(s).strip() for s in (f.get("source_ids") or []) if str(s or "").strip()))
        for qrec in (f.get("quantitative_evidence") or []):
            metric = str(qrec.get("metric") or "").strip().lower()
            if not metric:
                continue
            metric_family = metric.split("(")[0].strip()
            ctx_key = (
                str(qrec.get("model") or "").strip().lower(),
                str(qrec.get("dataset") or "").strip().lower(),
            )
            diff = qrec.get("absolute_difference")
            exp = qrec.get("experimental_score")
            base = qrec.get("baseline_score")
            direction = None
            if isinstance(diff, (int, float)) and diff != 0:
                direction = 1 if diff > 0 else -1
            elif isinstance(exp, (int, float)) and isinstance(base, (int, float)) and exp != base:
                direction = 1 if exp > base else -1
            quant_entries.append({
                "finding": f,
                "sids": f_sids,
                "metric_family": metric_family,
                "ctx_key": ctx_key,
                "direction": direction,
                "exp": exp,
                "qrec": qrec,
            })

    seen_quant_pairs = set()
    for i in range(len(quant_entries)):
        for j in range(i + 1, len(quant_entries)):
            a, b = quant_entries[i], quant_entries[j]
            if not a["sids"] or not b["sids"] or a["sids"] == b["sids"]:
                continue
            if a["metric_family"] != b["metric_family"]:
                continue
            # Require at least one matching context (model or dataset) when both are specified
            if a["ctx_key"] != b["ctx_key"] and (any(a["ctx_key"]) and any(b["ctx_key"])):
                continue
            if not any(a["ctx_key"]) and not any(b["ctx_key"]):
                continue

            opposing_dir = (
                a["direction"] is not None
                and b["direction"] is not None
                and a["direction"] != b["direction"]
            )
            large_div = False
            if (
                isinstance(a["exp"], (int, float))
                and isinstance(b["exp"], (int, float))
                and max(abs(a["exp"]), abs(b["exp"])) > 0
            ):
                rel_gap = abs(a["exp"] - b["exp"]) / max(abs(a["exp"]), abs(b["exp"]))
                large_div = rel_gap >= 0.25

            if not (opposing_dir or large_div):
                continue

            pair_key = (
                a["metric_family"],
                a["ctx_key"],
                tuple(sorted([a["sids"], b["sids"]])),
            )
            if pair_key in seen_quant_pairs:
                continue
            seen_quant_pairs.add(pair_key)

            pos_entry, neg_entry = (a, b) if (a["direction"] or 0) >= (b["direction"] or 0) else (b, a)
            ctx_label = " / ".join(p for p in a["ctx_key"] if p) or "shared benchmark"
            reason = "opposing effect directions" if opposing_dir else "divergent quantitative magnitudes (>=25%)"
            contradictions.append({
                "question_id": f"{pos_entry['finding'].get('question_id', 'Q')} vs {neg_entry['finding'].get('question_id', 'Q')}",
                "contradiction_type": "quantitative_conflict",
                "severity": "high" if opposing_dir else "moderate",
                "support_source_ids": list(pos_entry["sids"]),
                "counter_source_ids": list(neg_entry["sids"]),
                "support_claims": [_format_claim_with_sources(pos_entry["finding"])],
                "counter_claims": [_format_claim_with_sources(neg_entry["finding"])],
                "dimensions": {
                    "metric": a["metric_family"],
                    "context": ctx_label,
                },
                "description": (
                    f"Quantitative conflict on '{a['metric_family']}' ({ctx_label}) "
                    f"between {', '.join(pos_entry['sids'])} and {', '.join(neg_entry['sids'])}: {reason}."
                ),
            })

    # 3. Cross-question stance conflicts sharing same model or dataset
    if len(findings_by_qid) > 1:
        all_supports = [f for f in all_findings if f.get("stance") == "support"]
        all_counters = [f for f in all_findings if f.get("stance") == "counter"]
        seen_cross = set()
        for s in all_supports:
            s_dims = {
                str(q.get(k)).strip().lower()
                for q in (s.get("quantitative_evidence") or [])
                for k in ("model", "dataset")
                if q.get(k)
            }
            if not s_dims:
                continue
            for c in all_counters:
                if s.get("question_id") == c.get("question_id"):
                    continue
                c_dims = {
                    str(q.get(k)).strip().lower()
                    for q in (c.get("quantitative_evidence") or [])
                    for k in ("model", "dataset")
                    if q.get(k)
                }
                overlap = s_dims & c_dims
                if not overlap:
                    continue
                cross_key = (s.get("question_id"), c.get("question_id"), tuple(sorted(overlap)))
                if cross_key in seen_cross:
                    continue
                seen_cross.add(cross_key)
                contradictions.append({
                    "question_id": f"{s.get('question_id', 'Q')} vs {c.get('question_id', 'Q')}",
                    "contradiction_type": "cross_question_conflict",
                    "severity": "moderate",
                    "support_source_ids": _collect_finding_sids([s]),
                    "counter_source_ids": _collect_finding_sids([c]),
                    "support_claims": [_format_claim_with_sources(s)],
                    "counter_claims": [_format_claim_with_sources(c)],
                    "dimensions": {"shared_entities": sorted(overlap)},
                    "description": (
                        f"Cross-question tension between {s.get('question_id')} (support) and "
                        f"{c.get('question_id')} (counter) on {', '.join(sorted(overlap))}."
                    ),
                })

    return contradictions


def calculate_evidence_diversity(sources: List[Dict[str, Any]], all_findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute evidence diversity metrics across venues, models, benchmarks, and publication years.
    """
    venues = set()
    years = set()
    for s in sources:
        v = s.get("venue")
        if v:
            venues.add(str(v).strip())
        y = s.get("publication_year")
        if y:
            try:
                years.add(int(y))
            except (ValueError, TypeError):
                pass

    models = set()
    benchmarks = set()
    for f in all_findings:
        for q in f.get("quantitative_evidence", []):
            if q.get("model"):
                models.add(str(q["model"]).strip())
            if q.get("dataset"):
                benchmarks.add(str(q["dataset"]).strip())

    venue_score = min(1.0, len(venues) / 3.0) if venues else 0.3
    year_score = min(1.0, len(years) / 2.0) if years else 0.3
    model_score = min(1.0, len(models) / 2.0) if models else 0.3
    benchmark_score = min(1.0, len(benchmarks) / 2.0) if benchmarks else 0.3

    diversity_score = round(
        0.30 * venue_score + 0.25 * benchmark_score + 0.25 * model_score + 0.20 * year_score,
        2
    )

    return {
        "diversity_score": diversity_score,
        "unique_venues": sorted(venues),
        "unique_publication_years": sorted(years),
        "unique_models": sorted(models),
        "unique_benchmarks": sorted(benchmarks)
    }


def build_research_context(
    sources: List[Dict[str, Any]],
    extraction_bundle: Optional[Dict[str, Any]] = None,
    sufficiency_results: Optional[List[Dict[str, Any]]] = None,
    contradictions: Optional[List[Dict[str, Any]]] = None,
    max_sources: int = 12
) -> str:
    """
    Assemble retrieved source text, extracted findings, evidence sufficiency gaps,
    and empirical contradictions into a comprehensive grounded prompt context.
    """
    context_blocks = []

    # 1. Sources context
    for index, source in enumerate(sources[:max_sources], start=1):
        source_id = source.get("source_id", f"S{index}")
        title = source.get("title", "Unknown Title")
        url = source.get("url", "")
        source_type = source.get("source_type", "other")
        content = str(source.get("content") or "").strip()

        # Bibliographic metadata if available
        meta_items = []
        raw_authors = source.get("authors")
        if raw_authors:
            if isinstance(raw_authors, str):
                auth_list = [raw_authors]
            elif isinstance(raw_authors, list):
                auth_list = [
                    (a.get("name") or str(a)) if isinstance(a, dict) else str(a)
                    for a in raw_authors if a
                ]
            else:
                auth_list = [str(raw_authors)]
            if auth_list:
                auth_str = ", ".join(auth_list[:2]) + (" et al." if len(auth_list) > 2 else "")
                meta_items.append(f"Authors: {auth_str}")
        if source.get("publication_year"):
            meta_items.append(f"Year: {source['publication_year']}")
        if source.get("venue"):
            meta_items.append(f"Venue: {source['venue']}")
        if source.get("citation_count") is not None:
            meta_items.append(f"Citations: {source['citation_count']}")

        meta_header = f" [{', '.join(meta_items)}]" if meta_items else ""

        # Truncate content snippet to avoid exceeding context budget
        snippet = content[:1500] if content else "(No text content retrieved)"

        context_blocks.append(
            f"--- SOURCE [{source_id}] ({source_type}){meta_header} ---\n"
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Content:\n{snippet}\n"
        )

    # 2. Extracted findings summary
    findings_context = ""
    all_findings = []
    if extraction_bundle and isinstance(extraction_bundle, dict):
        all_findings = extraction_bundle.get("all_findings", [])
        if all_findings:
            f_lines = []
            for f in all_findings[:20]:
                fid = f.get("finding_id", "F")
                claim = f.get("claim", "")
                stance = str(f.get("stance") or "context")
                srcs = ", ".join(f.get("source_ids", []))
                f_lines.append(f"- [{fid}] ({stance.upper()}, sources: {srcs}): {claim}")
            findings_context = "\nKEY EXTRACTED FINDINGS:\n" + "\n".join(f_lines) + "\n\n"

    # 3. Sufficiency and Evidence Gaps
    gaps_context = ""
    if sufficiency_results:
        gap_lines = []
        for sr in sufficiency_results:
            qid = sr.get("question_id", "")
            status = "SUFFICIENT" if sr.get("sufficient") else "INSUFFICIENT"
            gaps = sr.get("evidence_gaps", [])
            gap_desc = f" (GAPS: {'; '.join(gaps)})" if gaps else ""
            gap_lines.append(f"- {qid}: {status}{gap_desc}")
        if gap_lines:
            gaps_context = "EVIDENCE SUFFICIENCY & IDENTIFIED GAPS:\n" + "\n".join(gap_lines) + "\n\n"

    # 4. Empirical Contradictions
    contradiction_context = ""
    active_contradictions = contradictions if contradictions is not None else detect_empirical_contradictions(all_findings)
    if active_contradictions:
        c_lines = []
        for c in active_contradictions:
            qid = c.get("question_id", "")
            supp = "; ".join(c.get("support_claims", [])[:2])
            count = "; ".join(c.get("counter_claims", [])[:2])
            c_lines.append(f"- [{qid}] SUPPORT: {supp} | COUNTER: {count}")
        contradiction_context = "IDENTIFIED EMPIRICAL CONTRADICTIONS & TENSIONS:\n" + "\n".join(c_lines) + "\n\n"

    return findings_context + gaps_context + contradiction_context + "\n".join(context_blocks)


def generate_research_summary(
    gemini_client,
    topic: str,
    sources: List[Dict[str, Any]],
    extraction_bundle: Optional[Dict[str, Any]] = None,
    sufficiency_results: Optional[List[Dict[str, Any]]] = None,
    contradictions: Optional[List[Dict[str, Any]]] = None,
    model: str = DEFAULT_MODEL
) -> str:
    """
    Generate a synthesis summary grounded strictly in the retrieved evidence,
    actively addressing evidence gaps and empirical contradictions.
    """
    if not sources:
        return f"No sources retrieved for topic: {topic}"

    context = build_research_context(
        sources,
        extraction_bundle=extraction_bundle,
        sufficiency_results=sufficiency_results,
        contradictions=contradictions
    )

    prompt = f"""You are a scientific research synthesis assistant.

Research Topic:
{topic}

Below are the primary sources, evidence findings, sufficiency status, and identified contradictions gathered by the autonomous researcher:

{context}

Write a comprehensive, evidence-backed research summary addressing the topic.

Requirements:
1. Ground every substantive statement strictly in the provided extracted findings and sources. Do NOT invent facts or numbers.
2. Cite all claims using exact source IDs: [S1], [OA-W...], [S2-...], etc.
3. Explicitly state the empirical consensus and analyze counter-evidence, failure modes, or bottlenecks.
4. Highlight quantitative findings, metrics, and benchmark results when present in the sources.
5. CONTRADICTION ANALYSIS: If empirical contradictions or tensions are identified, explicitly analyze why the findings diverge (e.g. task complexity, baseline sophistication, model scale, coordination protocols).
6. SUMMARY GROUNDING & UNRESOLVED GAPS:
   - Do NOT draw conclusions stronger than the evidence collected.
   - If any research question is marked INSUFFICIENT or lists open evidence gaps, you MUST qualify your conclusions.
   - You MUST include a dedicated concluding section titled '**Unresolved Evidence Gaps & Empirical Uncertainties**' that explicitly details the unresolved gaps and empirical limitations.
7. Write in professional, objective, academic prose (3-5 paragraphs).
"""

    with measure_op("llm_summary"):
        response = gemini_client.models.generate_content(
            model=model,
            contents=prompt
        )
    record_counter("llm_calls", 1)
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        pt = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        ct = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        tt = getattr(response.usage_metadata, "total_token_count", 0) or (pt + ct)
        record_counter("prompt_tokens", pt)
        record_counter("candidate_tokens", ct)
        record_counter("total_tokens", tt)

    if not response or not response.text:
        raise RuntimeError("Gemini returned an empty research summary.")

    return response.text.strip()

