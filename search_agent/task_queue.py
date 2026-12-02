"""
search_agent/task_queue.py

Section 8: Background Task Queue & Real-Time Server-Sent Events (SSE) Streaming
Executes 30-90s research runs as background tasks to prevent HTTP request timeouts,
and formats live stage transitions and spinners as Server-Sent Events (SSE).
"""

import json
import os
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Generator, List, Optional


def format_sse_event(event_type: str, data: Dict[str, Any], event_id: Optional[str] = None) -> str:
    """Format a dictionary payload as a W3C-compliant Server-Sent Events (SSE) frame."""
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event_type:
        lines.append(f"event: {event_type}")
    lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
    return "\n".join(lines) + "\n\n"


class BackgroundTaskQueue:
    """
    Asynchronous background worker queue for long-running research jobs (30-90s).
    Supports durable SQLite job storage, optional Redis job dispatch, and an in-process
    thread-pool or external worker consumer (`search_agent.worker`).
    """

    def __init__(
        self,
        max_workers: int = 4,
        redis_url: Optional[str] = None,
        db_path: Optional[str] = None,
        in_process: bool = True,
    ):
        self.max_workers = max_workers
        self.redis_url = redis_url
        self.db_path = db_path or ":memory:"
        self.in_process = in_process
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._db_lock = threading.Lock()
        self._redis_client = self._connect_redis(redis_url)

        if self.db_path != ":memory:":
            dirname = os.path.dirname(self.db_path)
            if dirname:
                os.makedirs(dirname, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @staticmethod
    def _connect_redis(redis_url: Optional[str]):
        if not redis_url:
            return None
        try:
            import redis
            client = redis.from_url(redis_url, decode_responses=True)
            client.ping()
            return client
        except Exception:
            return None

    def _init_schema(self) -> None:
        with self._db_lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    org_id TEXT,
                    user_id TEXT,
                    topic TEXT NOT NULL,
                    research_mode TEXT NOT NULL DEFAULT 'AUTONOMOUS',
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def _persist_job(self, job_state: Dict[str, Any]) -> None:
        with self._db_lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, org_id, user_id, topic, research_mode,
                    status, phase, events_json, result_json, error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    phase = excluded.phase,
                    events_json = excluded.events_json,
                    result_json = excluded.result_json,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    job_state["job_id"],
                    job_state.get("org_id"),
                    job_state.get("user_id"),
                    job_state["topic"],
                    job_state.get("research_mode", "AUTONOMOUS"),
                    job_state["status"],
                    job_state["phase"],
                    json.dumps(job_state.get("events", []), ensure_ascii=False),
                    json.dumps(job_state.get("result"), ensure_ascii=False, default=str)
                    if job_state.get("result") is not None
                    else None,
                    job_state.get("error"),
                    job_state["created_at"],
                    job_state["updated_at"],
                ),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "org_id": row["org_id"],
            "user_id": row["user_id"],
            "topic": row["topic"],
            "research_mode": row["research_mode"],
            "status": row["status"],
            "phase": row["phase"],
            "events": json.loads(row["events_json"] or "[]"),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def enqueue_job_spec(
        self,
        topic: str,
        org_id: Optional[str] = None,
        user_id: Optional[str] = None,
        research_mode: str = "AUTONOMOUS",
    ) -> str:
        """Persist a queued job spec for consumption by an external Redis/DB worker."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = time.time()
        job_state: Dict[str, Any] = {
            "job_id": job_id,
            "org_id": org_id,
            "user_id": user_id,
            "topic": topic,
            "research_mode": research_mode,
            "status": "queued",
            "phase": "queued",
            "events": [],
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        self._jobs[job_id] = job_state
        self._persist_job(job_state)
        if self._redis_client is not None:
            try:
                self._redis_client.rpush("ara:jobs:queue", job_id)
            except Exception:
                pass
        return job_id

    def enqueue(
        self,
        fn: Callable[..., Any],
        *args: Any,
        topic: str = "",
        org_id: Optional[str] = None,
        user_id: Optional[str] = None,
        research_mode: str = "AUTONOMOUS",
        **kwargs: Any,
    ) -> str:
        """Enqueue a background research run and return its job_id immediately."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = time.time()
        job_state: Dict[str, Any] = {
            "job_id": job_id,
            "org_id": org_id,
            "user_id": user_id,
            "topic": topic,
            "research_mode": research_mode,
            "status": "queued",
            "phase": "queued",
            "events": [],
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        self._jobs[job_id] = job_state
        self._persist_job(job_state)

        def _emit_job_event(event_name: str, payload: Dict[str, Any]) -> None:
            evt = {
                "index": len(job_state["events"]),
                "event": event_name,
                "payload": payload,
                "timestamp": time.time(),
            }
            job_state["events"].append(evt)
            job_state["phase"] = event_name
            job_state["updated_at"] = time.time()
            self._persist_job(job_state)

        def _runner():
            job_state["status"] = "running"
            _emit_job_event("job_started", {"job_id": job_id, "topic": topic})
            try:
                call_kwargs = dict(kwargs)
                if "on_event" not in call_kwargs:
                    call_kwargs["on_event"] = _emit_job_event
                result = fn(*args, **call_kwargs)
                job_state["result"] = result
                job_state["status"] = "completed"
                _emit_job_event("job_completed", {"job_id": job_id})
                return result
            except Exception as exc:
                job_state["status"] = "failed"
                job_state["error"] = str(exc)
                _emit_job_event("job_failed", {"job_id": job_id, "error": str(exc)})
                raise

        job_state["_future"] = self._pool.submit(_runner)
        return job_id

    def process_next_job(self, handler: Callable[..., Any]) -> Optional[str]:
        """Claim and execute the next queued job from Redis or durable SQLite storage."""
        job_id: Optional[str] = None
        if self._redis_client is not None:
            try:
                job_id = self._redis_client.lpop("ara:jobs:queue")
            except Exception:
                job_id = None

        if not job_id:
            with self._db_lock:
                row = self._conn.execute(
                    "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if row:
                    job_id = row["job_id"]

        if not job_id:
            return None

        job_state = self.get_job(job_id)
        if not job_state or job_state["status"] != "queued":
            return None

        self._jobs[job_id] = job_state

        def _emit_job_event(event_name: str, payload: Dict[str, Any]) -> None:
            evt = {
                "index": len(job_state["events"]),
                "event": event_name,
                "payload": payload,
                "timestamp": time.time(),
            }
            job_state["events"].append(evt)
            job_state["phase"] = event_name
            job_state["updated_at"] = time.time()
            self._persist_job(job_state)

        job_state["status"] = "running"
        _emit_job_event("job_started", {"job_id": job_id, "topic": job_state["topic"]})
        try:
            result = handler(job_state, on_event=_emit_job_event)
            job_state["result"] = result
            job_state["status"] = "completed"
            _emit_job_event("job_completed", {"job_id": job_id})
        except Exception as exc:
            job_state["status"] = "failed"
            job_state["error"] = str(exc)
            _emit_job_event("job_failed", {"job_id": job_id, "error": str(exc)})
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        if job is not None:
            return {k: v for k, v in job.items() if k != "_future"}
        with self._db_lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_job(row)

    def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        if job and job.get("_future") is not None:
            try:
                job["_future"].result(timeout=timeout)
            except Exception:
                pass
            return self.get_job(job_id)

        deadline = time.time() + timeout
        while time.time() < deadline:
            persisted = self.get_job(job_id)
            if not persisted:
                return None
            if persisted["status"] in ("completed", "failed"):
                return persisted
            time.sleep(0.05)
        return self.get_job(job_id)

    def stream_sse(self, job_id: str, poll_interval: float = 0.05) -> Generator[str, None, None]:
        """
        Generator yielding Server-Sent Events (SSE) frames for live stage transitions
        until the background job completes or fails.
        """
        cursor = 0
        while True:
            job = self.get_job(job_id)
            if not job:
                yield format_sse_event("error", {"error": f"Unknown job_id: {job_id}"})
                return

            events: List[Dict[str, Any]] = job["events"]
            while cursor < len(events):
                evt = events[cursor]
                yield format_sse_event(
                    evt["event"],
                    {"job_id": job_id, "phase": evt["event"], **evt["payload"]},
                    event_id=str(evt["index"]),
                )
                cursor += 1

            if job["status"] in ("completed", "failed"):
                yield format_sse_event(
                    "done",
                    {"job_id": job_id, "status": job["status"], "error": job["error"]},
                )
                return

            time.sleep(poll_interval)

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        with self._db_lock:
            self._conn.close()
