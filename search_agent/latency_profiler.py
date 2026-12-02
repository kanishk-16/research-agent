"""
search_agent/latency_profiler.py

Temporary, development-only latency profiler for Autonomous Research Agent (ARA).
Provides high-resolution wall-clock timing via time.perf_counter(), accurate non-overlapping
concurrent timing via interval unions, thread-safe execution counters, automated 7-day JSON
retention cleanup, and concise terminal reporting.
"""

from contextlib import contextmanager
import datetime
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple


# Global active profiler instance
_ACTIVE_PROFILER: Optional["RunProfiler"] = None
_PROFILER_LOCK = threading.Lock()


def is_profiling_enabled() -> bool:
    """
    Check if latency profiling is enabled via ARA_ENABLE_LATENCY_PROFILING.
    Defaults to True in development and False in production.
    """
    env_val = os.getenv("ARA_ENABLE_LATENCY_PROFILING")
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on", "enabled")

    app_env = (
        os.getenv("ARA_ENV")
        or os.getenv("ENV")
        or os.getenv("ENVIRONMENT")
        or "development"
    ).strip().lower()

    return app_env not in ("production", "prod")


def compute_wall_clock_duration(intervals: List[Tuple[float, float]]) -> float:
    """
    Compute non-overlapping wall-clock duration from a list of (start, end) intervals
    using interval union. Avoids artificially summing concurrent overlapping operations.
    """
    if not intervals:
        return 0.0

    valid_intervals = [
        (float(start), float(end))
        for start, end in intervals
        if end >= start
    ]
    if not valid_intervals:
        return 0.0

    sorted_intervals = sorted(valid_intervals, key=lambda x: x[0])
    merged: List[Tuple[float, float]] = []
    cur_start, cur_end = sorted_intervals[0]

    for start, end in sorted_intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))

    return round(sum(end - start for start, end in merged), 4)


class RunProfiler:
    """
    Reusable run-level latency profiler.
    Measures macro-stages, micro-operations, and execution counters.
    """

    def __init__(
        self,
        run_id: Optional[str] = None,
        topic: str = "",
        metrics_dir: str = "data/metrics",
        enabled: Optional[bool] = None,
    ):
        self.enabled = is_profiling_enabled() if enabled is None else bool(enabled)
        self.run_id = run_id or f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.topic = topic
        self.metrics_dir = metrics_dir

        self.start_perf: Optional[float] = None
        self.end_perf: Optional[float] = None
        self.start_datetime = datetime.datetime.now().isoformat()
        self.status = "initialized"
        self.error: Optional[str] = None

        self._lock = threading.Lock()
        self._stages: Dict[str, List[Tuple[float, float]]] = {}
        self._operations: Dict[str, List[Tuple[float, float]]] = {}
        self._unique_sets: Dict[str, set] = {}
        self._llm_requests: List[Dict[str, Any]] = []
        self._counters: Dict[str, float] = {
            "sources_discovered": 0,
            "unique_sources_discovered": 0,
            "sources_selected": 0,
            "unique_sources_selected": 0,
            "sources_retrieved": 0,
            "retrieval_attempts": 0,
            "successful_retrieval_attempts": 0,
            "unique_successfully_retrieved_sources": 0,
            "duplicate_retrievals": 0,
            "sources_reused_across_questions": 0,
            "sources_reused_in_targeted_rounds": 0,
            "failed_retrievals": 0,
            "pdf_downloads": 0,
            "search_requests_tavily": 0,
            "search_requests_openalex": 0,
            "search_requests_semantic_scholar": 0,
            "llm_calls": 0,
            "llm_retries": 0,
            "llm_fallbacks": 0,
            "llm_backoff_seconds": 0.0,
            "prompt_tokens": 0,
            "candidate_tokens": 0,
            "total_tokens": 0,
            "targeted_research_rounds": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def start(self) -> "RunProfiler":
        """Start the run profiler timer and register as the active profiler."""
        if not self.enabled:
            return self

        self.start_perf = time.perf_counter()
        self.status = "running"
        set_active_profiler(self)
        return self

    def stop(self, status: str = "completed", error: Optional[str] = None) -> Dict[str, Any]:
        """
        Stop the profiler, finalize durations, save JSON report,
        run retention cleanup, and print terminal summary.
        """
        if not self.enabled:
            return {}

        with self._lock:
            if self.end_perf is None:
                self.end_perf = time.perf_counter()
            self.status = status
            if error is not None:
                self.error = str(error)

        report = self.to_dict()
        self.save_report(report)
        self.cleanup_old_reports(max_age_days=7)
        self.print_summary(report)

        global _ACTIVE_PROFILER
        with _PROFILER_LOCK:
            if _ACTIVE_PROFILER is self:
                _ACTIVE_PROFILER = None

        return report

    def __enter__(self) -> "RunProfiler":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self.enabled:
            return False

        if exc_type is not None:
            if issubclass(exc_type, KeyboardInterrupt):
                self.stop(status="cancelled", error="Cancelled by user")
            else:
                self.stop(status="failed", error=str(exc_val))
        else:
            self.stop(status="completed")
        return False

    @contextmanager
    def measure_stage(self, stage_name: str):
        """Context manager to measure the wall-clock execution of a pipeline stage."""
        if not self.enabled:
            yield
            return

        t0 = time.perf_counter()
        try:
            yield
        finally:
            t1 = time.perf_counter()
            with self._lock:
                if stage_name not in self._stages:
                    self._stages[stage_name] = []
                self._stages[stage_name].append((t0, t1))

    @contextmanager
    def measure_operation(self, op_name: str):
        """Context manager to measure an individual operation (supports concurrent operations)."""
        if not self.enabled:
            yield
            return

        t0 = time.perf_counter()
        try:
            yield
        finally:
            t1 = time.perf_counter()
            with self._lock:
                if op_name not in self._operations:
                    self._operations[op_name] = []
                self._operations[op_name].append((t0, t1))

    def record_operation_duration(self, op_name: str, start_time: float, end_time: float):
        """Directly record an operation start and end time."""
        if not self.enabled:
            return
        with self._lock:
            if op_name not in self._operations:
                self._operations[op_name] = []
            self._operations[op_name].append((start_time, end_time))

    def increment_counter(self, name: str, count: float = 1):
        """Thread-safely increment an execution counter."""
        if not self.enabled:
            return
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + count

    def add_unique_items(self, counter_name: str, items: List[Any]) -> int:
        """Thread-safely add items to a unique set and sync the corresponding counter."""
        if not self.enabled or not items:
            return 0
        with self._lock:
            bucket = self._unique_sets.setdefault(counter_name, set())
            for item in items:
                if item:
                    bucket.add(str(item))
            self._counters[counter_name] = len(bucket)
            return len(bucket)

    def record_llm_request(
        self,
        *,
        requested_model: str,
        actual_model: str,
        role: str,
        duration_seconds: float,
        attempt: int,
        total_attempts: int,
        success: bool,
        error_category: Optional[str] = None,
        exception: Optional[str] = None,
        fallback_reason: Optional[str] = None,
        prompt_tokens: int = 0,
        candidate_tokens: int = 0,
        total_tokens: int = 0,
        backoff_seconds: float = 0.0,
    ) -> None:
        """Record sanitized per-request LLM observability metadata."""
        if not self.enabled:
            return
        entry = {
            "requested_model": requested_model,
            "actual_model": actual_model,
            "role": role,
            "duration_seconds": round(max(0.0, float(duration_seconds)), 4),
            "attempt": int(attempt),
            "total_attempts": int(total_attempts),
            "success": bool(success),
            "error_category": error_category,
            "exception": exception,
            "fallback_reason": fallback_reason,
            "prompt_tokens": int(prompt_tokens or 0),
            "candidate_tokens": int(candidate_tokens or 0),
            "total_tokens": int(total_tokens or 0),
            "backoff_seconds": round(max(0.0, float(backoff_seconds)), 4),
        }
        with self._lock:
            self._llm_requests.append(entry)
            if not success and error_category in ("retry", "timeout", "rate_limit", "skip"):
                self._counters["llm_retries"] = self._counters.get("llm_retries", 0) + 1
            if fallback_reason:
                self._counters["llm_fallbacks"] = self._counters.get("llm_fallbacks", 0) + 1
            if backoff_seconds > 0:
                self._counters["llm_backoff_seconds"] = round(
                    self._counters.get("llm_backoff_seconds", 0.0) + float(backoff_seconds), 4
                )

    def get_total_duration(self) -> float:
        """Get the total wall-clock execution time in seconds."""
        if self.start_perf is None:
            return 0.0
        end = self.end_perf if self.end_perf is not None else time.perf_counter()
        return round(max(0.0, end - self.start_perf), 4)

    def to_dict(self) -> Dict[str, Any]:
        """Convert collected timings and counters into a structured report dictionary."""
        with self._lock:
            end = self.end_perf if self.end_perf is not None else time.perf_counter()
            total_duration = round(max(0.0, end - self.start_perf), 4)

            stage_timings: Dict[str, Dict[str, float]] = {}
            for sname, intervals in self._stages.items():
                dur = compute_wall_clock_duration(intervals)
                pct = round((dur / total_duration * 100.0), 2) if total_duration > 0 else 0.0
                stage_timings[sname] = {
                    "duration_seconds": dur,
                    "percentage_of_total": pct,
                }

            operation_timings: Dict[str, Dict[str, Any]] = {}
            for oname, intervals in self._operations.items():
                if not intervals:
                    continue
                wall_clock = compute_wall_clock_duration(intervals)
                durations = [max(0.0, end - start) for start, end in intervals]
                cum_duration = round(sum(durations), 4)
                count = len(durations)
                avg_dur = round(cum_duration / count, 4) if count > 0 else 0.0
                min_dur = round(min(durations), 4) if count > 0 else 0.0
                max_dur = round(max(durations), 4) if count > 0 else 0.0

                operation_timings[oname] = {
                    "count": count,
                    "wall_clock_duration_seconds": wall_clock,
                    "cumulative_duration_seconds": cum_duration,
                    "avg_duration_seconds": avg_dur,
                    "min_duration_seconds": min_dur,
                    "max_duration_seconds": max_dur,
                }

            counters_copy = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in self._counters.items()}
            all_stage_intervals = [iv for intervals in self._stages.values() for iv in intervals]
            measured_union = compute_wall_clock_duration(all_stage_intervals)
            unattributed = round(max(0.0, total_duration - measured_union), 4)
            unattributed_pct = round((unattributed / total_duration * 100.0), 2) if total_duration > 0 else 0.0
            llm_requests_copy = list(self._llm_requests)

        successful_models = [r["actual_model"] for r in llm_requests_copy if r.get("success") and r.get("actual_model")]
        models_used = sorted(set(successful_models))
        final_successful_model = successful_models[-1] if successful_models else None
        return {
            "run_id": self.run_id,
            "timestamp": self.start_datetime,
            "topic": self.topic,
            "status": self.status,
            "error": self.error,
            "total_execution_time_seconds": total_duration,
            "stage_timings": stage_timings,
            "operation_timings": operation_timings,
            "execution_counters": counters_copy,
            "timing_reconciliation": {
                "total_wall_clock_seconds": total_duration,
                "measured_stage_union_seconds": measured_union,
                "unattributed_seconds": unattributed,
                "unattributed_percentage": unattributed_pct,
            },
            "llm_observability": {
                "summary": {
                    "total_attempts_recorded": len(llm_requests_copy),
                    "successful_calls": sum(1 for r in llm_requests_copy if r.get("success")),
                    "failed_attempts": sum(1 for r in llm_requests_copy if not r.get("success")),
                    "fallback_count": sum(1 for r in llm_requests_copy if r.get("fallback_reason")),
                    "total_backoff_seconds": round(sum(r.get("backoff_seconds", 0.0) for r in llm_requests_copy), 4),
                    "models_used": models_used,
                    "final_successful_model": final_successful_model,
                },
                "requests": llm_requests_copy,
            },
        }

    def save_report(self, report: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Save profiling JSON report to data/metrics/profile_run_<run_id>.json."""
        if not self.enabled:
            return None

        data = report if report is not None else self.to_dict()
        try:
            os.makedirs(self.metrics_dir, exist_ok=True)
            report_path = os.path.join(self.metrics_dir, f"profile_run_{self.run_id}.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return report_path
        except Exception as exc:
            print(f"[LatencyProfiler Warning] Failed to save report: {exc}")
            return None

    def cleanup_old_reports(self, max_age_days: int = 7) -> int:
        """
        Delete profiling JSON files older than max_age_days.
        Only cleans files matching profile_run_*.json generated by this profiler.
        """
        if not os.path.isdir(self.metrics_dir):
            return 0

        cutoff = time.time() - (max_age_days * 86400)
        deleted_count = 0

        try:
            for fname in os.listdir(self.metrics_dir):
                if fname.startswith("profile_run_") and fname.endswith(".json"):
                    fpath = os.path.join(self.metrics_dir, fname)
                    try:
                        if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                            os.remove(fpath)
                            deleted_count += 1
                    except OSError:
                        pass
        except Exception:
            pass

        return deleted_count

    def print_summary(self, report: Optional[Dict[str, Any]] = None):
        """Print a concise terminal latency summary card."""
        data = report if report is not None else self.to_dict()
        total_s = data.get("total_execution_time_seconds", 0.0)
        mins = int(total_s // 60)
        secs = total_s % 60
        time_str = f"{mins}m {secs:04.1f}s" if mins > 0 else f"{secs:.2f}s"

        status_str = str(data.get("status", "unknown")).upper()
        topic_preview = (data.get("topic") or "N/A")[:70]

        print("\n" + "=" * 70)
        print(f"ARA LATENCY PROFILER SUMMARY (Run ID: {data.get('run_id')})")
        print("=" * 70)
        print(f"Topic:  {topic_preview}")
        print(f"Status: {status_str} | Total Wall-Clock Time: {time_str} ({total_s:.2f}s)")
        if data.get("error"):
            print(f"Error:  {data.get('error')}")

        stage_timings = data.get("stage_timings", {})
        if stage_timings:
            print("\nSTAGE BREAKDOWN:")
            for sname, sdata in stage_timings.items():
                dur = sdata.get("duration_seconds", 0.0)
                pct = sdata.get("percentage_of_total", 0.0)
                print(f"  - {sname:<30} {dur:>7.2f}s  ({pct:>5.1f}%)")

        reconciliation = data.get("timing_reconciliation", {})
        if reconciliation:
            print(
                f"  [Reconciliation] Measured Stage Union: "
                f"{reconciliation.get('measured_stage_union_seconds', 0.0):.2f}s | "
                f"Unattributed: {reconciliation.get('unattributed_seconds', 0.0):.2f}s "
                f"({reconciliation.get('unattributed_percentage', 0.0):.1f}%)"
            )

        counters = data.get("execution_counters", {})
        print("\nKEY EXECUTION COUNTERS:")
        print(
            f"  - Sources:   {counters.get('sources_discovered', 0)} discovered | "
            f"{counters.get('sources_selected', 0)} selected | "
            f"{counters.get('sources_retrieved', 0)} retrieved | "
            f"{counters.get('failed_retrievals', 0)} failed"
        )
        print(f"  - PDFs:      {counters.get('pdf_downloads', 0)} downloaded/parsed")
        print(
            f"  - Searches:  {counters.get('search_requests_tavily', 0)} Tavily | "
            f"{counters.get('search_requests_openalex', 0)} OpenAlex | "
            f"{counters.get('search_requests_semantic_scholar', 0)} Semantic Scholar"
        )
        print(
            f"  - LLM Calls: {counters.get('llm_calls', 0)} calls "
            f"({counters.get('total_tokens', 0)} tokens) | "
            f"Targeted Rounds: {counters.get('targeted_research_rounds', 0)}"
        )
        report_path = os.path.join(self.metrics_dir, f"profile_run_{self.run_id}.json")
        print(f"Report: {report_path}")
        print("=" * 70 + "\n")


# ----------------------------------------------------------------------
# Global Profiler Access & Safe Helper Functions
# ----------------------------------------------------------------------

def get_active_profiler() -> Optional[RunProfiler]:
    """Retrieve the currently active RunProfiler instance."""
    with _PROFILER_LOCK:
        return _ACTIVE_PROFILER


def set_active_profiler(profiler: Optional[RunProfiler]):
    """Set the currently active RunProfiler instance."""
    global _ACTIVE_PROFILER
    with _PROFILER_LOCK:
        _ACTIVE_PROFILER = profiler


@contextmanager
def measure_stage(stage_name: str):
    """
    Measure execution duration of a macro pipeline stage.
    Safely no-ops if profiling is disabled or no profiler is active.
    """
    prof = get_active_profiler()
    if prof and prof.enabled:
        with prof.measure_stage(stage_name):
            yield
    else:
        yield


@contextmanager
def measure_op(op_name: str):
    """
    Measure execution duration of an individual operation.
    Safely no-ops if profiling is disabled or no profiler is active.
    """
    prof = get_active_profiler()
    if prof and prof.enabled:
        with prof.measure_operation(op_name):
            yield
    else:
        yield


def record_counter(name: str, count: float = 1):
    """
    Increment an execution counter on the active profiler.
    Safely no-ops if profiling is disabled or no profiler is active.
    """
    prof = get_active_profiler()
    if prof and prof.enabled:
        prof.increment_counter(name, count=count)


def record_unique_items(counter_name: str, items: List[Any]):
    """Record unique items into a set counter on the active profiler."""
    prof = get_active_profiler()
    if prof and prof.enabled:
        prof.add_unique_items(counter_name, items)


def record_llm_request(**kwargs):
    """Record per-request LLM observability metadata on the active profiler."""
    prof = get_active_profiler()
    if prof and prof.enabled:
        prof.record_llm_request(**kwargs)
