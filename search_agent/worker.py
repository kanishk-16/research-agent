"""
search_agent/worker.py

Durable background job worker that consumes queued research jobs from Redis/SQLite
and executes the full Planner -> ResearchOrchestrator -> Report pipeline.
"""

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def execute_research_job(
    job_spec: Dict[str, Any],
    on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    orchestrator_factory: Optional[Callable[[], Any]] = None,
    output_root: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a single research job end-to-end and write artifacts to an isolated per-job directory.
    """
    topic = str(job_spec.get("topic") or "").strip()
    job_id = str(job_spec.get("job_id") or "job_local")
    if not topic:
        raise ValueError("Research job topic cannot be empty")

    base_dir = Path(output_root or os.getenv("ARA_OUTPUT_DIR", "data/runs")) / job_id
    base_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = str(base_dir / "research_evidence.json")
    md_path = str(base_dir / "research_report.md")
    json_path = str(base_dir / "research_report.json")
    html_path = str(base_dir / "research_report.html")

    if orchestrator_factory is not None:
        return orchestrator_factory(
            topic=topic,
            job_id=job_id,
            output_dir=str(base_dir),
            on_event=on_event,
        )

    from google import genai
    from tavily import TavilyClient
    from planner.planner import create_research_plan
    from search_agent.orchestrator import ResearchOrchestrator

    gemini_key = os.getenv("GEMINI_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not gemini_key or not tavily_key:
        raise RuntimeError("GEMINI_API_KEY and TAVILY_API_KEY must be configured to run research jobs.")

    gemini_client = genai.Client(api_key=gemini_key)
    tavily_client = TavilyClient(api_key=tavily_key)

    if on_event:
        on_event("planning_start", {"topic": topic})
    model = os.getenv("ARA_MODEL", "gemini-3.5-flash")
    research_plan = create_research_plan(gemini_client, model, topic)
    if on_event:
        on_event("planning_complete", {"topic": topic, "question_count": len(research_plan.get("questions", []))})

    orchestrator = ResearchOrchestrator(
        gemini_client=gemini_client,
        tavily_client=tavily_client,
        on_event=on_event,
    )
    pipeline_result = orchestrator.execute_pipeline(
        topic=topic,
        research_plan=research_plan,
        evidence_output_path=evidence_path,
        synthesize_report=True,
        html_report_path=html_path,
        md_report_path=md_path,
        json_report_path=json_path,
        run_id=job_id,
    )
    report_artifact = pipeline_result.get("report_artifact") or {}
    return {
        "job_id": job_id,
        "topic": topic,
        "status": "completed",
        "report_artifact": report_artifact,
        "report_markdown": report_artifact.get("report_markdown", ""),
        "artifacts": {
            "evidence_path": evidence_path,
            "md_report_path": md_path,
            "json_report_path": json_path,
            "html_report_path": html_path,
        },
    }


def run_worker_forever(
    redis_url: Optional[str] = None,
    db_path: Optional[str] = None,
    poll_interval: float = 0.5,
    max_jobs: Optional[int] = None,
) -> int:
    """Consume queued jobs from Redis/SQLite until max_jobs is reached or interrupted."""
    from search_agent.task_queue import BackgroundTaskQueue

    queue = BackgroundTaskQueue(
        redis_url=redis_url or os.getenv("REDIS_URL"),
        db_path=db_path or os.getenv("ARA_JOBS_DB", "data/ara_jobs.sqlite"),
        in_process=False,
    )
    processed = 0
    try:
        while max_jobs is None or processed < max_jobs:
            job_id = queue.process_next_job(execute_research_job)
            if job_id:
                processed += 1
            else:
                time.sleep(poll_interval)
    finally:
        queue.close()
    return processed


if __name__ == "__main__":
    run_worker_forever()
