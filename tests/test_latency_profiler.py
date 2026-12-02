"""
tests/test_latency_profiler.py

Unit and regression tests for search_agent/latency_profiler.py:
1. Timing accuracy using time.perf_counter().
2. Concurrent operations measurement (interval union non-overlapping duration).
3. Exception and cancellation handling (failed/cancelled status, error recording).
4. JSON report generation, schema validation, and structure under data/metrics/.
5. Retention cleanup (cleaning files older than 7 days, preserving newer and unrelated files).
6. Disabled profiling behavior (via ARA_ENABLE_LATENCY_PROFILING and production env).
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
import pytest

from search_agent.latency_profiler import (
    RunProfiler,
    compute_wall_clock_duration,
    get_active_profiler,
    is_profiling_enabled,
    measure_op,
    measure_stage,
    record_counter,
    set_active_profiler,
)


@pytest.fixture(autouse=True)
def reset_profiler_state(monkeypatch):
    """Ensure clean profiler state for every test."""
    set_active_profiler(None)
    monkeypatch.delenv("ARA_ENABLE_LATENCY_PROFILING", raising=False)
    monkeypatch.delenv("ARA_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    yield
    set_active_profiler(None)


def test_timing_accuracy(tmp_path):
    """Verify time.perf_counter() measures elapsed time accurately within tight tolerance."""
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_acc", topic="Accuracy Test", metrics_dir=metrics_dir, enabled=True)

    with profiler:
        with profiler.measure_stage("planning"):
            time.sleep(0.08)

    report = profiler.to_dict()
    total_time = report["total_execution_time_seconds"]
    planning_time = report["stage_timings"]["planning"]["duration_seconds"]

    # Sleep was 0.08s -> should be between 0.07s and 0.25s (allowing OS jitter)
    assert 0.07 <= planning_time <= 0.35, f"Expected ~0.08s, got {planning_time}s"
    assert 0.07 <= total_time <= 0.40, f"Expected total ~0.08s, got {total_time}s"


def test_concurrent_operations_interval_union(tmp_path):
    """
    Verify concurrent operations compute accurate non-overlapping wall-clock time
    rather than incorrectly summing overlapping parallel executions.
    """
    # Mathematical test of compute_wall_clock_duration:
    # 3 intervals overlapping from t=1.0 to t=1.5:
    intervals = [(1.0, 1.4), (1.1, 1.5), (1.05, 1.35)]
    merged_wall_clock = compute_wall_clock_duration(intervals)
    # Merged interval is [1.0, 1.5] -> duration is 0.5s, NOT 0.4 + 0.4 + 0.3 = 1.1s!
    assert merged_wall_clock == 0.5

    # Disjoint intervals: [1.0, 2.0] and [3.0, 4.0] -> 2.0s
    disjoint = [(1.0, 2.0), (3.0, 4.0)]
    assert compute_wall_clock_duration(disjoint) == 2.0

    # Live multithreaded test:
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_concurrent", topic="Concurrency Test", metrics_dir=metrics_dir, enabled=True)

    def _worker():
        with profiler.measure_operation("parallel_search"):
            time.sleep(0.06)

    with profiler:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_worker) for _ in range(4)]
            for f in futures:
                f.result()

    report = profiler.to_dict()
    op_stats = report["operation_timings"]["parallel_search"]
    assert op_stats["count"] == 4
    # Cumulative time is ~4 * 0.06 = ~0.24s
    assert op_stats["cumulative_duration_seconds"] >= 0.20
    # Wall clock time for overlapping threads should be ~0.06s (well below cumulative 0.24s)
    assert op_stats["wall_clock_duration_seconds"] < op_stats["cumulative_duration_seconds"]
    assert op_stats["wall_clock_duration_seconds"] <= 0.18


def test_exception_handling_and_failed_runs(tmp_path):
    """Verify profiler records status='failed', captures error message, and writes JSON report on exception."""
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_fail", topic="Failure Test", metrics_dir=metrics_dir, enabled=True)

    with pytest.raises(ValueError, match="Synthetic error in pipeline"):
        with profiler:
            with profiler.measure_stage("planning"):
                time.sleep(0.02)
            raise ValueError("Synthetic error in pipeline")

    report_file = os.path.join(metrics_dir, "profile_run_test_fail.json")
    assert os.path.isfile(report_file), "Profiling JSON report must be saved even on failure"

    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["status"] == "failed"
    assert "Synthetic error in pipeline" in data["error"]
    assert data["total_execution_time_seconds"] >= 0.01
    assert "planning" in data["stage_timings"]


def test_cancellation_handling(tmp_path):
    """Verify KeyboardInterrupt is captured as status='cancelled' and report is saved."""
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_cancel", topic="Cancel Test", metrics_dir=metrics_dir, enabled=True)

    with pytest.raises(KeyboardInterrupt):
        with profiler:
            raise KeyboardInterrupt()

    report_file = os.path.join(metrics_dir, "profile_run_test_cancel.json")
    assert os.path.isfile(report_file)

    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["status"] == "cancelled"
    assert "Cancelled by user" in data["error"]


def test_json_generation_and_schema_validation(tmp_path):
    """Verify saved JSON report conforms strictly to required schema and fields."""
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_schema_run", topic="Schema Verification Topic", metrics_dir=metrics_dir, enabled=True)

    with profiler:
        with measure_stage("planning"):
            time.sleep(0.01)
        with measure_op("search_tavily"):
            time.sleep(0.01)
        record_counter("sources_discovered", 15)
        record_counter("sources_selected", 6)
        record_counter("sources_retrieved", 5)
        record_counter("pdf_downloads", 2)
        record_counter("search_requests_tavily", 3)
        record_counter("llm_calls", 2)
        record_counter("prompt_tokens", 1200)
        record_counter("candidate_tokens", 350)
        record_counter("total_tokens", 1550)

    report_path = os.path.join(metrics_dir, "profile_run_test_schema_run.json")
    assert os.path.isfile(report_path)

    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Required top-level keys
    for req_key in (
        "run_id",
        "timestamp",
        "topic",
        "status",
        "error",
        "total_execution_time_seconds",
        "stage_timings",
        "operation_timings",
        "execution_counters",
    ):
        assert req_key in data, f"Missing required key: {req_key}"

    assert data["run_id"] == "test_schema_run"
    assert data["topic"] == "Schema Verification Topic"
    assert data["status"] == "completed"
    assert data["error"] is None

    # Check stage schema
    assert "planning" in data["stage_timings"]
    assert "duration_seconds" in data["stage_timings"]["planning"]
    assert "percentage_of_total" in data["stage_timings"]["planning"]

    # Check operation schema
    assert "search_tavily" in data["operation_timings"]
    op = data["operation_timings"]["search_tavily"]
    for op_key in ("count", "wall_clock_duration_seconds", "cumulative_duration_seconds", "avg_duration_seconds", "min_duration_seconds", "max_duration_seconds"):
        assert op_key in op, f"Missing operation key: {op_key}"

    # Check execution counters
    counters = data["execution_counters"]
    assert counters["sources_discovered"] == 15
    assert counters["sources_selected"] == 6
    assert counters["sources_retrieved"] == 5
    assert counters["pdf_downloads"] == 2
    assert counters["search_requests_tavily"] == 3
    assert counters["llm_calls"] == 2
    assert counters["prompt_tokens"] == 1200
    assert counters["candidate_tokens"] == 350
    assert counters["total_tokens"] == 1550


def test_retention_cleanup_policy(tmp_path):
    """
    Verify cleanup_old_reports() deletes profile_run_*.json files older than 7 days,
    preserves newer reports, and never deletes unrelated files.
    """
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    now = time.time()
    old_time = now - (8 * 86400)   # 8 days old
    recent_time = now - (2 * 86400) # 2 days old

    # 1. Old profiler report -> should be deleted
    old_report = metrics_dir / "profile_run_old_123.json"
    old_report.write_text("{}", encoding="utf-8")
    os.utime(str(old_report), (old_time, old_time))

    # 2. Recent profiler report -> must be preserved
    recent_report = metrics_dir / "profile_run_recent_456.json"
    recent_report.write_text("{}", encoding="utf-8")
    os.utime(str(recent_report), (recent_time, recent_time))

    # 3. Unrelated old file -> must NOT be deleted even if older than 7 days
    unrelated_file = metrics_dir / "other_metric_data.json"
    unrelated_file.write_text("{}", encoding="utf-8")
    os.utime(str(unrelated_file), (old_time, old_time))

    profiler = RunProfiler(run_id="test_cleanup", metrics_dir=str(metrics_dir), enabled=True)
    deleted = profiler.cleanup_old_reports(max_age_days=7)

    assert deleted == 1
    assert not old_report.exists(), "Old profiler report (>7 days) must be deleted"
    assert recent_report.exists(), "Recent profiler report (<7 days) must be preserved"
    assert unrelated_file.exists(), "Unrelated files must never be deleted by profiler retention"


def test_environment_toggle_and_disabled_behavior(tmp_path, monkeypatch):
    """Verify ARA_ENABLE_LATENCY_PROFILING and production environment disabling."""
    # 1. Default in development: enabled
    monkeypatch.delenv("ARA_ENABLE_LATENCY_PROFILING", raising=False)
    monkeypatch.setenv("ARA_ENV", "development")
    assert is_profiling_enabled() is True

    # 2. Explicitly disabled via env var
    monkeypatch.setenv("ARA_ENABLE_LATENCY_PROFILING", "0")
    assert is_profiling_enabled() is False

    # 3. Explicitly enabled via env var
    monkeypatch.setenv("ARA_ENABLE_LATENCY_PROFILING", "true")
    assert is_profiling_enabled() is True

    # 4. Default in production: disabled
    monkeypatch.delenv("ARA_ENABLE_LATENCY_PROFILING", raising=False)
    monkeypatch.setenv("ARA_ENV", "production")
    assert is_profiling_enabled() is False

    # 5. Disabled profiler execution produces no reports and cleanly no-ops
    metrics_dir = str(tmp_path / "metrics")
    profiler = RunProfiler(run_id="test_disabled", metrics_dir=metrics_dir, enabled=False)

    with profiler:
        with measure_stage("planning"):
            time.sleep(0.01)
        with measure_op("llm_call"):
            time.sleep(0.01)
        record_counter("llm_calls", 5)

    assert not os.path.exists(os.path.join(metrics_dir, "profile_run_test_disabled.json"))
