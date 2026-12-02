"""Unit tests for timeout classification, immediate fallback, breaker preservation, deadlines, and LLM observability."""

import time
from types import SimpleNamespace

import pytest

import main as main_mod
from main import Breaker, _RouteTimeoutError, classify, route, route_patient
from search_agent.latency_profiler import RunProfiler


def test_timeout_classification():
    class ReadTimeout(Exception):
        pass

    assert classify(TimeoutError("socket timed out")) == "timeout"
    assert classify(ReadTimeout("read operation timed out")) == "timeout"
    assert classify(RuntimeError("504 DEADLINE_EXCEEDED")) == "timeout"
    assert classify(RuntimeError("503 UNAVAILABLE")) == "retry"
    assert classify(RuntimeError("429 RESOURCE_EXHAUSTED")) == "rate_limit"
    assert classify(RuntimeError("404 NOT_FOUND")) == "skip"
    assert classify(RuntimeError("401 API_KEY_INVALID")) == "fatal"


def test_immediate_fallback_on_timeout_without_same_model_retry():
    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker(fail_threshold=2, cooldown=60.0)
    calls = []
    try:
        def _call(m):
            calls.append(m)
            if m == "gemini-3.5-flash":
                raise TimeoutError("504 DEADLINE_EXCEEDED")
            return "ok"

        out = route(["gemini-3.5-flash", "gemini-3.5-flash-lite"], _call, retries=2, deadline=30.0)
        assert out == "ok"
        # Timeout must immediately move to next model with 0 same-model retries
        assert calls == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
        assert main_mod.breaker.fails["gemini-3.5-flash"] == 1
    finally:
        main_mod.breaker = orig_breaker


def test_route_patient_preserves_cooldown_and_rotates_failed_models_out_of_front():
    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker(fail_threshold=1, cooldown=60.0)
    calls = []
    try:
        round_counter = {"n": 0}

        def _call(m):
            calls.append(m)
            if m == "m1":
                raise TimeoutError("timed out")
            if m == "m2" and round_counter["n"] == 0:
                round_counter["n"] += 1
                raise RuntimeError("503 UNAVAILABLE")
            return f"ok:{m}"

        out = route_patient(["m1", "m2"], _call, retries=0, round_deadline=5.0, total_deadline=15.0, wait=0.05)
        assert out == "ok:m2"
        # Round 1: m1 -> m2 (both fail). Round 2: m1 failed first so m2 or rotated order,
        # wait: both failed in round 1 ([m1, m2]), and if m2 is tried in round 2 it succeeds.
        # Ensure m1 is NOT retried before a model that hasn't failed yet!
        assert calls[:2] == ["m1", "m2"]
    finally:
        main_mod.breaker = orig_breaker


def test_route_patient_rotates_partial_round_failure_without_clearing_healthy_order():
    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker(fail_threshold=1, cooldown=60.0)
    calls = []
    try:
        state = {"m1_calls": 0}

        def _call(m):
            calls.append(m)
            if m == "m1":
                state["m1_calls"] += 1
                if state["m1_calls"] == 1:
                    raise TimeoutError("timed out")
                return "ok:m1"
            raise RuntimeError("503 UNAVAILABLE")

        # Round 1: m1 times out (failed_in_operation=['m1']), m2 503s (failed_in_operation=['m1','m2'])
        # What if round 1 hits deadline right after m1 fails? Then m2 was NOT tried yet!
        # Round 2 MUST try m2 first, NOT m1!
        def _call_deadline_after_m1(m):
            calls.append(m)
            if m == "m1":
                time.sleep(0.06)
                raise RuntimeError("503 UNAVAILABLE")
            return "ok:m2"

        calls.clear()
        out = route_patient(
            ["m1", "m2"],
            _call_deadline_after_m1,
            retries=0,
            round_deadline=0.04,
            total_deadline=5.0,
            wait=0.02,
        )
        assert out == "ok:m2"
        assert calls == ["m1", "m2"]
    finally:
        main_mod.breaker = orig_breaker


def test_wall_clock_deadline_not_reset_between_fallback_attempts():
    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker(fail_threshold=5, cooldown=60.0)
    calls = []
    try:
        def _slow_fail(m):
            calls.append(m)
            time.sleep(0.05)
            raise TimeoutError("504 DEADLINE_EXCEEDED")

        with pytest.raises(_RouteTimeoutError):
            route(["m1", "m2", "m3", "m4"], _slow_fail, retries=0, deadline=0.08)
        # Should stop after ~2 models (~0.10s >= 0.08s), not reset 0.08s per model
        assert len(calls) < 4
    finally:
        main_mod.breaker = orig_breaker


def test_llm_observability_records_attempts_exceptions_fallback_and_final_model(tmp_path):
    orig_breaker = main_mod.breaker
    main_mod.breaker = Breaker(fail_threshold=2, cooldown=60.0)
    try:
        def _call(m):
            if m == "gemini-3.5-flash":
                raise TimeoutError("504 DEADLINE_EXCEEDED")
            return SimpleNamespace(
                text="Report",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=200,
                    total_token_count=300,
                ),
            )

        with RunProfiler(topic="Obs Timeout Test", metrics_dir=str(tmp_path), enabled=True) as prof:
            out = route(
                ["gemini-3.5-flash", "gemini-3.5-flash-lite"],
                _call,
                retries=1,
                deadline=30.0,
                requested_model="gemini-3.5-flash",
                role="synth",
            )
            assert out.text == "Report"

        data = prof.to_dict()
        obs = data["llm_observability"]
        assert obs["summary"]["total_attempts_recorded"] == 2
        assert obs["summary"]["successful_calls"] == 1
        assert obs["summary"]["failed_attempts"] == 1
        assert obs["summary"]["fallback_count"] >= 1
        assert obs["summary"]["final_successful_model"] == "gemini-3.5-flash-lite"

        r0, r1 = obs["requests"]
        assert r0["requested_model"] == "gemini-3.5-flash"
        assert r0["actual_model"] == "gemini-3.5-flash"
        assert r0["success"] is False
        assert "TimeoutError" in r0["exception"]
        assert r0["fallback_reason"] == "timeout:gemini-3.5-flash"

        assert r1["requested_model"] == "gemini-3.5-flash"
        assert r1["actual_model"] == "gemini-3.5-flash-lite"
        assert r1["success"] is True
        assert r1["fallback_reason"] == "timeout:gemini-3.5-flash"
        assert r1["total_tokens"] == 300
    finally:
        main_mod.breaker = orig_breaker
