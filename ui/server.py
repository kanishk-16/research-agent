"""
AARA — Flask backend server

Connects the AARA browser UI to the Phase 1 Planner,
Phase 2 Research pipeline, and Phase 3 Calibrated Synthesizer
(same flow and structured progress events as main.py).

Usage (from project root):
  .\\venv\\Scripts\\activate
  python ui/server.py

Then open:  http://localhost:5000
"""

import copy
import json
import os
import sys
import time
import queue
import threading
from pathlib import Path


# ==========================================================
# PROJECT PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

PLAN_FILE = DATA_DIR / "research_plan.json"
EVIDENCE_FILE = DATA_DIR / "research_evidence.json"
REPORT_JSON_FILE = DATA_DIR / "research_report.json"
REPORT_MD_FILE = DATA_DIR / "research_report.md"
REPORT_HTML_FILE = DATA_DIR / "research_report.html"

sys.path.insert(0, str(ROOT))


# ==========================================================
# FLASK / ENVIRONMENT
# ==========================================================

from flask import Flask, Response, jsonify, request, send_file
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL = "gemini-3.5-flash"


# ==========================================================
# FLASK APPLICATION
# ==========================================================

app = Flask(
    __name__,
    static_folder=str(UI_DIR),
    static_url_path="",
)

CORS(app)


# ==========================================================
# CURRENT SESSION STATE
# ==========================================================

_state = {
    "phase": "idle",
    "stage": "idle",
    "topic": "",
    "plan": None,
    "evidence": None,
    "report": None,
    "error": None,
    "is_demo": False,
    "run_gen": 0,
    "events": [],
}


# ==========================================================
# SSE EVENT LOG (MULTI-CONSUMER SAFE)
# ==========================================================

_events_cond = threading.Condition()


def _emit(message: str = "", type_: str = "info", run_gen: int = None, **extra):
    """
    Push a progress event to the current run's event log and wake all SSE listeners.
    """
    if run_gen is not None and run_gen != _state["run_gen"]:
        return
    payload = {
        "message": message,
        "type": type_,
        "timestamp": time.strftime("%H:%M:%S"),
        **extra,
    }
    with _events_cond:
        _state["events"].append(payload)
        _events_cond.notify_all()


def _set_phase(phase: str, stage: str = "", run_gen: int = None):
    """
    Update current pipeline phase/stage and notify frontend.
    """
    if run_gen is not None and run_gen != _state["run_gen"]:
        return
    _state["phase"] = phase
    if stage:
        _state["stage"] = stage
    elif phase in ("idle", "done", "error"):
        _state["stage"] = phase

    _emit(
        phase,
        type_="phase",
        run_gen=run_gen,
        phase=phase,
        stage=_state["stage"],
    )


def _clear_message_queue():
    """
    Clear event log for a new research run.
    """
    with _events_cond:
        _state["events"] = []
        _events_cond.notify_all()


# ==========================================================
# FILE SAVING
# ==========================================================

def _save_plan(plan):
    """
    Save current Phase 1 output.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PLAN_FILE, "w", encoding="utf-8") as file:
        json.dump(plan, file, indent=2, ensure_ascii=False)


def _build_final_screen_payload(
    report_artifact: dict,
    evidence_artifact: dict,
    sufficiency_results: list,
    research_rounds: int,
) -> dict:
    """
    Extract final summary metrics matching ARAConsole.show_final_screen in main.py.
    """
    cal = (report_artifact or {}).get("epistemic_calibration", {})
    confidence_score = float(cal.get("confidence_score") or 0.0)
    confidence_tier = str(cal.get("confidence_tier") or "MODERATE")

    stats = (evidence_artifact or {}).get("statistics", {})
    total_sources = stats.get("selected_sources") or len((evidence_artifact or {}).get("sources", []))

    total_quant = stats.get("quantitative_findings")
    if total_quant is None:
        total_quant = sum(int(sr.get("quantitative_count", 0)) for sr in (sufficiency_results or []))

    total_counter = stats.get("counter_findings")
    if total_counter is None:
        total_counter = sum(int(sr.get("counter_count", 0)) for sr in (sufficiency_results or []))

    if total_quant == 0 and total_counter == 0:
        for q in (evidence_artifact or {}).get("questions", []):
            for f in q.get("findings", []):
                if f.get("quantitative_evidence"):
                    total_quant += len(f["quantitative_evidence"])
                if f.get("stance") == "counter":
                    total_counter += 1

    return {
        "sufficiency_results": sufficiency_results or [],
        "confidence_score": confidence_score,
        "confidence_tier": confidence_tier,
        "total_sources": total_sources,
        "total_quant": total_quant,
        "total_counter": total_counter,
        "research_rounds": research_rounds,
        "plan_path": "data/research_plan.json",
        "evidence_path": "data/research_evidence.json",
        "report_path": "data/research_report.md",
        "html_path": "data/research_report.html",
    }


# ==========================================================
# STATIC UI (NO CACHE)
# ==========================================================

@app.after_request
def add_no_cache_headers(response):
    """
    Prevent browser caching of app.html and API responses during development.
    """
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/")
@app.route("/app.html")
def index():
    """
    Serve app.html with zero caching.
    """
    return send_file(UI_DIR / "app.html", max_age=0)


# ==========================================================
# SESSION STATUS
# ==========================================================

@app.route("/api/status")
def api_status():
    gemini_key = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    tavily_key = bool((os.getenv("TAVILY_API_KEY") or "").strip())
    s2_key = bool((os.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip())

    return jsonify({
        "phase": _state["phase"],
        "stage": _state["stage"],
        "topic": _state["topic"],
        "model": MODEL,
        "has_plan": _state["plan"] is not None,
        "has_evidence": _state["evidence"] is not None,
        "has_report": _state["report"] is not None,
        "is_demo": _state["is_demo"],
        "error": _state["error"],
        "providers": {
            "gemini": gemini_key,
            "tavily": tavily_key,
            "openalex": True,
            "semantic_scholar": "authenticated" if s2_key else "dual_mode",
        },
    })


@app.route("/api/plan")
def api_plan():
    plan = _state["plan"]
    if plan is None:
        return jsonify(None), 404
    return jsonify(plan)


@app.route("/api/evidence")
def api_evidence():
    evidence = _state["evidence"]
    if evidence is None:
        return jsonify(None), 404
    return jsonify(evidence)


@app.route("/api/report")
def api_report():
    report = _state["report"]
    if report is None:
        return jsonify(None), 404
    return jsonify(report)


@app.route("/api/report/html")
def api_report_html():
    if _state["evidence"] is not None and not REPORT_HTML_FILE.exists():
        try:
            from reports.html_renderer import render_html_report
            render_html_report(
                report_artifact=_state["report"] or {"topic": _state["topic"], "report_markdown": _state["evidence"].get("summary", "")},
                evidence_artifact=_state["evidence"],
                research_plan=_state["plan"] or {"topic": _state["topic"]},
                output_path=str(REPORT_HTML_FILE),
                is_demo=bool(_state.get("is_demo")),
            )
        except Exception:
            pass

    if REPORT_HTML_FILE.exists() and (_state["report"] is not None or _state["evidence"] is not None):
        return send_file(REPORT_HTML_FILE, max_age=0)
    return Response(
        "<html><body style='font-family:monospace;background:#0e1008;color:#b4c676;padding:2rem;'>No HTML report generated in current session yet. Run /research or /demo first.</body></html>",
        status=404,
        mimetype="text/html",
    )


@app.route("/api/report/download")
def api_report_download():
    """
    Download the standalone academic HTML research report (research_report.html).
    """
    if _state["evidence"] is not None and (_state["report"] is None or not REPORT_HTML_FILE.exists()):
        try:
            from reports.html_renderer import render_html_report
            render_html_report(
                report_artifact=_state["report"] or {"topic": _state["topic"], "report_markdown": _state["evidence"].get("summary", "")},
                evidence_artifact=_state["evidence"],
                research_plan=_state["plan"] or {"topic": _state["topic"]},
                output_path=str(REPORT_HTML_FILE),
                is_demo=bool(_state.get("is_demo")),
            )
        except Exception:
            pass

    if REPORT_HTML_FILE.exists() and (_state["report"] is not None or _state["evidence"] is not None):
        return send_file(
            REPORT_HTML_FILE,
            as_attachment=True,
            download_name="research_report.html",
            max_age=0,
        )
    return jsonify({"error": "No report available to download yet."}), 404


# ==========================================================
# SERVER-SENT EVENTS
# ==========================================================

@app.route("/api/stream")
def api_stream():
    def event_stream():
        idx = 0
        gen = _state["run_gen"]
        while True:
            with _events_cond:
                if _state["run_gen"] != gen:
                    gen = _state["run_gen"]
                    idx = 0
                if idx >= len(_state["events"]):
                    _events_cond.wait(timeout=20)
                events_slice = _state["events"][idx:]
                idx += len(events_slice)

            if not events_slice:
                yield 'data: {"type":"heartbeat"}\n\n'
                continue

            for message in events_slice:
                yield f"data: {json.dumps(message)}\n\n"
                if message.get("phase") in ("done", "error"):
                    return

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ==========================================================
# RESET SESSION (NEW CHAT / CLEAR)
# ==========================================================

@app.route("/api/reset", methods=["POST"])
def api_reset():
    """
    Reset current session state for a fresh chat / home page.
    """
    _state["run_gen"] += 1
    _clear_message_queue()

    _state["phase"] = "idle"
    _state["stage"] = "idle"
    _state["topic"] = ""
    _state["plan"] = None
    _state["evidence"] = None
    _state["report"] = None
    _state["error"] = None
    _state["is_demo"] = False

    return jsonify({"status": "reset", "phase": "idle"})


# ==========================================================
# START FULL RESEARCH
# ==========================================================

@app.route("/api/research", methods=["POST"])
def api_research():
    body = request.get_json(silent=True) or {}
    topic = str(body.get("topic", "")).strip()

    if not topic:
        return jsonify({"error": "topic is required"}), 400

    _state["run_gen"] += 1
    current_gen = _state["run_gen"]
    _clear_message_queue()

    _state["phase"] = "planning"
    _state["stage"] = "planning"
    _state["topic"] = topic
    _state["plan"] = None
    _state["evidence"] = None
    _state["report"] = None
    _state["error"] = None
    _state["is_demo"] = False

    thread = threading.Thread(
        target=_run_pipeline,
        args=(topic, False, current_gen),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "status": "started",
        "topic": topic,
    })


# ==========================================================
# START PLAN ONLY
# ==========================================================

@app.route("/api/plan_only", methods=["POST"])
def api_plan_only():
    body = request.get_json(silent=True) or {}
    topic = str(body.get("topic", "")).strip()

    if not topic:
        return jsonify({"error": "topic is required"}), 400

    _state["run_gen"] += 1
    current_gen = _state["run_gen"]
    _clear_message_queue()

    _state["phase"] = "planning"
    _state["stage"] = "planning"
    _state["topic"] = topic
    _state["plan"] = None
    _state["evidence"] = None
    _state["report"] = None
    _state["error"] = None
    _state["is_demo"] = False

    thread = threading.Thread(
        target=_run_pipeline,
        args=(topic, True, current_gen),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "status": "started",
        "topic": topic,
    })


# ==========================================================
# START DEMO SIMULATION (OFFLINE)
# ==========================================================

@app.route("/api/demo", methods=["POST"])
def api_demo():
    from demo.demo_data import DEMO_TOPIC

    body = request.get_json(silent=True) or {}
    custom_topic = str(body.get("topic", "")).strip()
    topic = custom_topic or DEMO_TOPIC

    _state["run_gen"] += 1
    current_gen = _state["run_gen"]
    _clear_message_queue()

    _state["phase"] = "planning"
    _state["stage"] = "planning"
    _state["topic"] = topic
    _state["plan"] = None
    _state["evidence"] = None
    _state["report"] = None
    _state["error"] = None
    _state["is_demo"] = True

    thread = threading.Thread(
        target=_run_demo_pipeline,
        args=(topic, current_gen),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "status": "started",
        "topic": topic,
        "demo": True,
    })


def _run_demo_pipeline(topic: str, run_gen: int = None):
    """
    Simulate the full CLI step-tree workflow in the Web UI using deterministic demo data.
    """
    try:
        from demo.demo_data import (
            DEMO_PLAN,
            DEMO_ROUND1_SUFFICIENCY,
            DEMO_ROUND2_SUFFICIENCY,
            DEMO_EVIDENCE_ARTIFACT,
            DEMO_REPORT_ARTIFACT,
        )
        from reports.html_renderer import render_html_report

        plan = copy.deepcopy(DEMO_PLAN)
        plan["topic"] = topic
        evidence = copy.deepcopy(DEMO_EVIDENCE_ARTIFACT)
        evidence["topic"] = topic
        report = copy.deepcopy(DEMO_REPORT_ARTIFACT)
        report["topic"] = topic

        # 1. Planning
        _set_phase("planning", stage="planning")
        _emit("Planning research...", type_="spinner")
        time.sleep(0.18)

        _state["plan"] = plan
        _save_plan(plan)

        questions = plan.get("questions", [])
        has_counter = any(q.get("requires_counter_evidence", False) for q in questions)
        _emit(
            f"Generated {len(questions)} research questions",
            type_="planning_complete",
            question_count=len(questions),
            has_counter=has_counter,
            domain=plan.get("domain", "AI/ML"),
        )

        # 2. Searching
        _set_phase("researching", stage="discovery")
        _emit("Searching academic & web providers...", type_="spinner")
        time.sleep(0.20)

        _emit(
            "250 candidates -> 214 unique sources",
            type_="search_complete",
            providers=["Tavily", "OpenAlex", "Semantic Scholar"],
            candidate_count=544,
            unique_count=392,
        )

        # 3. Ranking & Retrieval
        _emit(
            "13 sources selected for deep retrieval",
            type_="ranking_complete",
            selected_count=13,
        )
        time.sleep(0.12)
        _emit(
            "Retrieved 13 / 13 sources",
            type_="retrieval_complete",
            retrieved=13,
            total=13,
        )

        # 4. Initial Evidence Evaluation (Round 1)
        _set_phase("researching", stage="extraction")
        _emit("Evaluating evidence...", type_="spinner")
        time.sleep(0.18)
        _emit(
            "Initial evidence evaluation complete",
            type_="evidence_evaluation",
            sufficiency_results=DEMO_ROUND1_SUFFICIENCY,
        )

        # 5. Evidence Gap & Targeted Re-Search
        _set_phase("researching", stage="sufficiency")
        gap_entries = [
            {"question_id": "Q2", "missing_requirements": ["quantitative_evidence"]},
            {"question_id": "Q3", "missing_requirements": ["counter_evidence"]},
        ]
        _emit(
            "Evidence gap detected",
            type_="evidence_gap",
            gap_entries=gap_entries,
        )
        _emit(
            "Launching targeted research...",
            type_="re_search_launch",
            actions=["searching quantitative evidence", "searching counter evidence"],
            additional_sources=0,
        )
        _emit("Executing targeted re-search round 1...", type_="spinner")
        time.sleep(0.18)

        _emit(
            "Retrieved 13 / 13 sources",
            type_="retrieval_complete",
            retrieved=13,
            total=13,
        )
        _emit("Re-evaluating evidence...", type_="spinner")
        time.sleep(0.15)
        _emit(
            "All questions sufficient",
            type_="evidence_evaluation",
            sufficiency_results=DEMO_ROUND2_SUFFICIENCY,
        )

        # 6. Calibrated Report Synthesis
        _set_phase("researching", stage="synthesis")
        _emit("Synthesizing calibrated research report...", type_="spinner")
        time.sleep(0.18)

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(EVIDENCE_FILE, "w", encoding="utf-8") as f:
            json.dump(evidence, f, indent=2, ensure_ascii=False)
        with open(REPORT_JSON_FILE, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        with open(REPORT_MD_FILE, "w", encoding="utf-8") as f:
            f.write(report.get("report_markdown", ""))

        render_html_report(
            report_artifact=report,
            evidence_artifact=evidence,
            research_plan=plan,
            output_path=str(REPORT_HTML_FILE),
            is_demo=True,
        )

        _state["evidence"] = evidence
        _state["report"] = report

        final_payload = _build_final_screen_payload(
            report_artifact=report,
            evidence_artifact=evidence,
            sufficiency_results=DEMO_ROUND2_SUFFICIENCY,
            research_rounds=2,
        )
        _emit(
            "Research complete",
            type_="final_screen",
            **final_payload,
        )
        _set_phase("done", stage="done")

    except Exception as exc:
        error_message = str(exc)
        _state["error"] = error_message
        _emit(f"Demo pipeline failed: {error_message}", type_="error")
        _set_phase("error", stage="error")


# ==========================================================
# LIVE PIPELINE (SAME EVENTS AS MAIN.PY)
# ==========================================================

def _run_pipeline(
    topic: str,
    plan_only: bool,
    run_gen: int = None,
):
    """
    Execute current AARA Phase 1 / Phase 2 / Phase 3 pipeline,
    streaming the structured CLI tree stages to the Web UI.
    """
    from search_agent.latency_profiler import RunProfiler
    profiler = RunProfiler(topic=topic)
    profiler.__enter__()
    _exc_info = (None, None, None)
    try:
        gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
        tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip().strip('"').strip("'")

        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY not found in .env (tip: run /demo for offline mode)")

        if not plan_only and not tavily_key:
            raise RuntimeError("TAVILY_API_KEY not found in .env (tip: run /demo for offline mode)")

        # ==================================================
        # PHASE 1 — PLANNING
        # ==================================================

        _set_phase("planning", stage="planning")
        _emit("Planning research...", type_="spinner")

        from main import _DualModeGeminiClient
        gemini_client = _DualModeGeminiClient(gemini_key)

        from planner.planner import create_research_plan
        plan = create_research_plan(
            gemini_client,
            MODEL,
            topic,
        )

        _state["plan"] = plan
        _save_plan(plan)

        questions = plan.get("questions", [])
        has_counter = any(q.get("requires_counter_evidence", False) for q in questions)

        _emit(
            f"Generated {len(questions)} research questions",
            type_="planning_complete",
            question_count=len(questions),
            has_counter=has_counter,
            domain=plan.get("domain", "—"),
        )

        if plan_only:
            _emit("Phase 1 complete — structured plan saved to data/research_plan.json.", type_="ok")
            _set_phase("done", stage="done")
            return

        # ==================================================
        # PHASE 2 & PHASE 3 — RESEARCH ORCHESTRATOR
        # ==================================================

        _set_phase("researching", stage="discovery")

        from tavily import TavilyClient
        tavily_client = TavilyClient(api_key=tavily_key)

        from search_agent.source_providers import OpenAlexProvider, SemanticScholarProvider
        openalex_provider = OpenAlexProvider()
        s2_provider = SemanticScholarProvider(tavily_client=tavily_client)

        from search_agent.orchestrator import ResearchOrchestrator

        research_rounds = 1
        discovery_progress_emitted = False

        def _handle_orchestrator_event(event_name: str, payload: dict):
            nonlocal research_rounds, discovery_progress_emitted

            if event_name == "discovery_start":
                discovery_progress_emitted = False
                _emit("Searching academic & web providers...", type_="spinner")

            elif event_name == "discovery_queries_resolved":
                q_count = payload.get("query_count", 0)
                if q_count:
                    _emit(
                        f"Searching {q_count} queries across Tavily, OpenAlex & Semantic Scholar...",
                        type_="spinner",
                    )

            elif event_name == "discovery_search_complete":
                discovery_progress_emitted = True
                raw_candidates = payload.get("candidate_count", 0)
                unique_count = payload.get("unique_count", 0)
                sel_count = payload.get("selected_count", 0)
                providers = ["Tavily", "OpenAlex", "Semantic Scholar"]
                _emit(
                    f"{raw_candidates} candidates -> {unique_count} unique sources",
                    type_="search_complete",
                    providers=providers,
                    candidate_count=raw_candidates,
                    unique_count=unique_count,
                )
                _emit(
                    f"{sel_count} sources selected for deep retrieval",
                    type_="ranking_complete",
                    selected_count=sel_count,
                )

            elif event_name == "discovery_retrieval_start":
                sel_count = payload.get("selected_count", 0)
                _emit(
                    f"Retrieving full text for {sel_count} sources...",
                    type_="spinner",
                )

            elif event_name == "discovery_complete":
                pkg = payload.get("research_pkg", [])
                sel_bundle = getattr(pkg, "selection_bundle", {})
                sel_count = len(sel_bundle.get("unique_selected_sources", []))

                if not discovery_progress_emitted:
                    raw_candidates = len(pkg) + getattr(pkg, "duplicates_merged", 0)
                    providers = ["Tavily", "OpenAlex", "Semantic Scholar"]
                    _emit(
                        f"{raw_candidates} candidates -> {len(pkg)} unique sources",
                        type_="search_complete",
                        providers=providers,
                        candidate_count=raw_candidates,
                        unique_count=len(pkg),
                    )
                    _emit(
                        f"{sel_count} sources selected for deep retrieval",
                        type_="ranking_complete",
                        selected_count=sel_count,
                    )

                ret_stats = getattr(pkg, "retrieval_stats", {})
                retrieved_ok = ret_stats.get("successes", sel_count)
                _emit(
                    f"Retrieved {retrieved_ok} / {sel_count} sources",
                    type_="retrieval_complete",
                    retrieved=retrieved_ok,
                    total=sel_count,
                )

            elif event_name == "extraction_start":
                _set_phase("researching", stage="extraction")
                _emit("Evaluating evidence...", type_="spinner")

            elif event_name == "sufficiency_complete":
                _set_phase("researching", stage="sufficiency")
                _emit(
                    "Evidence evaluation complete",
                    type_="evidence_evaluation",
                    sufficiency_results=payload.get("sufficiency_results", []),
                )

            elif event_name == "evidence_gaps_detected":
                _emit(
                    "Evidence gap detected",
                    type_="evidence_gap",
                    gap_entries=payload.get("gap_entries", []),
                )

            elif event_name == "targeted_research_start":
                research_rounds += 1
                _emit(
                    "Launching targeted research...",
                    type_="re_search_launch",
                    actions=payload.get("query_actions", []),
                    additional_sources=0,
                )
                _emit(
                    f"Executing targeted re-search round {payload.get('attempt', 1)}...",
                    type_="spinner",
                )

            elif event_name == "targeted_retrieval_complete":
                stats = payload.get("retrieval_stats", {})
                sel_cnt = payload.get("selected_count", 0)
                _emit(
                    f"Retrieved {stats.get('successes', sel_cnt)} / {sel_cnt} sources",
                    type_="retrieval_complete",
                    retrieved=stats.get("successes", sel_cnt),
                    total=sel_cnt,
                )
                _emit("Re-evaluating evidence...", type_="spinner")

            elif event_name == "targeted_sufficiency_evaluated":
                _emit(
                    "Re-evaluated evidence sufficiency",
                    type_="evidence_evaluation",
                    sufficiency_results=payload.get("sufficiency_results", []),
                )

            elif event_name == "summary_start":
                _set_phase("researching", stage="synthesis")
                _emit("Synthesizing calibrated research report...", type_="spinner")

            elif event_name == "summary_warning":
                _emit(f"[Warning] Summary generation fallback: {payload.get('error', '')}")

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        orchestrator = ResearchOrchestrator(
            gemini_client=gemini_client,
            tavily_client=tavily_client,
            openalex_provider=openalex_provider,
            semantic_scholar_provider=s2_provider,
            model=MODEL,
            max_retries=1,
            on_event=_handle_orchestrator_event,
        )
        pipeline_result = orchestrator.execute_pipeline(
            topic=topic,
            research_plan=plan,
            evidence_output_path=str(EVIDENCE_FILE),
            synthesize_report=True,
            html_report_path=str(REPORT_HTML_FILE),
        )

        evidence_artifact = pipeline_result["evidence_artifact"]
        report_artifact = pipeline_result.get("report_artifact")
        sufficiency_results = pipeline_result.get("sufficiency_results", [])

        _state["evidence"] = evidence_artifact
        _state["report"] = report_artifact

        final_payload = _build_final_screen_payload(
            report_artifact=report_artifact,
            evidence_artifact=evidence_artifact,
            sufficiency_results=sufficiency_results,
            research_rounds=research_rounds,
        )
        _emit(
            "Research complete",
            type_="final_screen",
            **final_payload,
        )
        _set_phase("done", stage="done")

    except Exception as exc:
        import sys
        _exc_info = sys.exc_info()
        error_message = str(exc)
        _state["error"] = error_message
        _emit(
            f"Pipeline failed: {error_message}",
            type_="error",
        )
        _set_phase("error", stage="error")

        import traceback
        traceback.print_exc()

    finally:
        profiler.__exit__(*_exc_info)


# ==========================================================
# START SERVER
# ==========================================================

if __name__ == "__main__":

    print()
    print("=" * 64)
    print(" AARA — Autonomous Agentic Research Agent")
    print("=" * 64)
    print()
    print(" Fresh AARA session started.")
    print(" Previous research artifacts will NOT be restored.")
    print()
    print(" Server: http://localhost:5000")
    print()
    print("=" * 64)
    print()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
    )
