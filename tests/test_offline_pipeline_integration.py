"""
Offline end-to-end integration test exercising the real planner-to-report pipeline
with test doubles at the LLM and search provider boundaries.
"""

import json
import os
import tempfile
from types import SimpleNamespace

from planner.planner import create_research_plan
from search_agent.orchestrator import ResearchOrchestrator


class _FakeModels:
    def generate_content(self, **kwargs):
        contents = str(kwargs.get("contents", ""))
        prompt_lower = contents.lower()

        # 1. Planner stage (distinguished by planner prompt keywords)
        if "competing_hypotheses" in prompt_lower or "falsification_criteria" in prompt_lower or "research plan" in prompt_lower:
            from demo.demo_data import DEMO_PLAN
            full_plan = dict(DEMO_PLAN)
            enriched_questions = []
            for q in full_plan.get("questions", []):
                qc = dict(q)
                qc.setdefault("boundary_conditions", ["Standard QA evaluation"])
                qc.setdefault("depends_on", [])
                qc.setdefault("experimental_context_fields", ["model", "dataset"])
                qc.setdefault("preferred_source_types", ["peer-reviewed conference paper", "archival preprint from established repository"])
                qc.setdefault("quantitative_fields", ["metric", "baseline_score", "experimental_score"])
                enriched_questions.append(qc)
            full_plan["questions"] = enriched_questions
            full_plan.update({
                "allowed_conclusion_statuses": ["supported", "partially_supported", "not_supported", "conflicting", "insufficient_evidence"],
                "claim_evidence_contract": {
                    "require_support_or_contradict_label": True,
                    "distinguish_observation_interpretation_conclusion": True,
                    "required": True,
                    "require_source_location": True,
                },
                "evaluation_criteria": ["Accuracy and faithfulness against ground-truth QA benchmarks."],
                "evidence_sufficiency": {
                    "conflicting": "Conflicting studies.",
                    "high": "Multiple independent sources agree.",
                    "medium": "Limited coverage.",
                    "insufficient": "Cannot justify conclusions.",
                    "low": "Sparse evidence.",
                },
                "phase_2_output_contract": {
                    "required_source_fields": ["source_id", "title", "url", "source_type", "publication_date", "evidence_eligible"],
                    "required_final_fields": ["unanswered_questions", "stopping_criteria", "overall_conclusion"],
                    "required_claim_fields": ["claim_id", "claim", "supporting_source_ids", "contradicting_source_ids", "confidence"],
                    "required_question_fields": ["id", "status", "claims", "quantitative_evidence", "limitations"],
                },
                "source_policy": {
                    "tiers": [{"tier": 1, "source_types": ["peer-reviewed conference paper"], "role": "evidence"}],
                    "evidence_eligible_source_types": ["peer-reviewed conference paper", "archival preprint from established repository"],
                    "discovery_only_source_types": ["industry research blog"],
                },
                "stopping_criteria": {
                    "require_minimum_primary_sources": True,
                    "require_counter_evidence_when_applicable": True,
                    "require_all_high_priority_questions_covered": True,
                    "require_contradictions_investigated": True,
                    "require_major_claims_supported": True,
                    "require_quantitative_evidence_when_applicable": True,
                    "require_minimum_total_sources": True,
                    "maximum_search_rounds": 3,
                    "maximum_total_queries": 20,
                },
            })
            return SimpleNamespace(text=json.dumps(full_plan))

        # 2. Extraction stage
        if "extract" in prompt_lower or "findings" in prompt_lower:
            if "synthesizer" in prompt_lower or "report structure requirements" in prompt_lower:
                md = (
                    "# RAG hallucination reduction\n\n"
                    "## 1. Executive Summary & Epistemic Calibration\n"
                    "RAG improved GPT-4 accuracy on HotpotQA to 78.0% compared to 64.0% closed-book baseline [S1].\n\n"
                    "## 2. Evidence Analysis by Sub-Question\n"
                    "- On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy vs 64.0% closed-book baseline [S1].\n"
                )
                return SimpleNamespace(text=md)

            extract_payload = {
                "findings": [
                    {
                        "finding_id": "Q1-F1",
                        "question_id": "Q1",
                        "source_ids": ["S1"],
                        "claim": "RAG improved GPT-4 accuracy on HotpotQA from 64.0% to 78.0%.",
                        "stance": "support",
                        "confidence": "high",
                        "evidence": [
                            {
                                "evidence_type": "quantitative",
                                "evidence_text": "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% closed-book baseline (+14.0%).",
                            }
                        ],
                        "quantitative_evidence": [
                            {
                                "metric": "Accuracy %",
                                "model": "GPT-4",
                                "dataset": "HotpotQA",
                                "baseline": "closed-book",
                                "baseline_score": 64.0,
                                "experimental_score": 78.0,
                                "absolute_difference": 14.0,
                            }
                        ],
                    }
                ]
            }
            return SimpleNamespace(text=json.dumps(extract_payload))

        # 3. Default synthesis fallback
        return SimpleNamespace(
            text=(
                "# RAG hallucination reduction\n\n"
                "GPT-4 with RAG achieved 78.0% accuracy vs 64.0% closed-book baseline [S1].\n"
            )
        )


class _FakeGeminiClient:
    def __init__(self):
        self.models = _FakeModels()


class _FakeTavilyClient:
    def search(self, query: str, **kwargs):
        return {
            "results": [
                {
                    "title": "Empirical Evaluation of RAG on HotpotQA",
                    "url": "https://arxiv.org/abs/2401.00001",
                    "content": (
                        "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% closed-book baseline (+14.0%). "
                        "Empirical results across 1,000 multi-hop questions demonstrate consistent gains."
                    ),
                    "score": 0.95,
                }
            ]
        }

    def extract(self, urls):
        return {
            "results": [
                {
                    "url": u,
                    "raw_content": (
                        "On HotpotQA, GPT-4 with RAG achieved 78.0% accuracy compared to the 64.0% closed-book baseline (+14.0%). "
                        "Empirical results across 1,000 multi-hop questions demonstrate consistent gains."
                    ),
                }
                for u in (urls or [])
            ]
        }


class _FailingOpenAlexProvider:
    def search(self, *args, **kwargs):
        raise RuntimeError("503 Service Unavailable (simulated provider outage)")


class _EmptySemanticScholarProvider:
    def search(self, *args, **kwargs):
        return []


def test_offline_planner_to_report_pipeline_with_provider_failure():
    gemini = _FakeGeminiClient()
    tavily = _FakeTavilyClient()
    openalex = _FailingOpenAlexProvider()
    s2 = _EmptySemanticScholarProvider()

    from demo.demo_data import DEMO_TOPIC
    plan = create_research_plan(gemini, "gemini-3.5-flash", DEMO_TOPIC)
    assert plan and len(plan.get("questions", [])) >= 1

    with tempfile.TemporaryDirectory() as tmpdir:
        evidence_path = os.path.join(tmpdir, "research_evidence.json")
        html_path = os.path.join(tmpdir, "research_report.html")
        md_path = os.path.join(tmpdir, "research_report.md")
        json_path = os.path.join(tmpdir, "research_report.json")

        orchestrator = ResearchOrchestrator(
            gemini_client=gemini,
            tavily_client=tavily,
            openalex_provider=openalex,
            semantic_scholar_provider=s2,
            max_retries=0,
        )
        result = orchestrator.execute_pipeline(
            topic=DEMO_TOPIC,
            research_plan=plan,
            evidence_output_path=evidence_path,
            synthesize_report=True,
            html_report_path=html_path,
            md_report_path=md_path,
            json_report_path=json_path,
        )

        # 1. All output artifacts created
        for p in (evidence_path, html_path, md_path, json_path):
            assert os.path.exists(p), f"Missing expected artifact: {p}"

        # 2. Citation resolution & final report verification passed
        report_art = result["report_artifact"]
        assert "verification" in report_art
        assert report_art["verification"]["passed"] is True, f"Verification failed: {report_art['verification']}"
        assert report_art["verification"]["unknown_citations"] == []
        assert report_art["verification"]["source_linkage_rate"] == 1.0

        # 3. Useful result produced despite OpenAlex provider failure
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()
        assert "78.0%" in md_content or "RAG" in md_content
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        assert "https://arxiv.org/abs/2401.00001" in html_content
