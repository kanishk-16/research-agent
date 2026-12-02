"""
ui/fastapi_app.py

Section 8: Asynchronous FastAPI Backend with OpenAPI/Swagger Documentation,
Background Task Queue Integration, and Server-Sent Events (SSE) Live Streaming.
"""

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from search_agent.auth_manager import JWTAuthManager, MultiTenantWorkspaceManager
from search_agent.task_queue import BackgroundTaskQueue
from search_agent.worker import execute_research_job


class ResearchRunRequest(BaseModel):
    topic: str = Field(..., min_length=3, description="Scientific or technical research topic to investigate.")
    research_mode: Optional[str] = Field(default="AUTONOMOUS", description="Execution mode.")
    org_id: Optional[str] = Field(default=None, description="Optional multi-tenant organization ID.")


class ResearchJobStatusResponse(BaseModel):
    job_id: str
    org_id: Optional[str] = None
    topic: str
    status: str
    phase: str
    events: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


def _extract_bearer_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise ValueError("Missing or invalid Authorization Bearer token")
    token = authorization[len("Bearer "):].strip()
    if not token:
        raise ValueError("Empty Bearer token")
    return token


def create_fastapi_app(
    task_queue: Optional[BackgroundTaskQueue] = None,
    workspace_mgr: Optional[MultiTenantWorkspaceManager] = None,
    jwt_secret: Optional[str] = None,
    master_secret: Optional[str] = None,
    orchestrator_factory: Optional[Callable[..., Dict[str, Any]]] = None,
    in_process_execution: Optional[bool] = None,
):
    """
    Create the FastAPI application (or lightweight OpenAPI-compatible ASGI adapter if
    `fastapi` package is not installed in the current environment).
    Enforces configured secrets, Bearer JWT auth, tenant/workspace isolation,
    and durable job + report retrieval.
    """
    jwt_mgr = JWTAuthManager(secret_key=jwt_secret)
    ws_mgr = workspace_mgr or MultiTenantWorkspaceManager(
        db_path=os.getenv("ARA_AUTH_DB", "data/ara_auth.sqlite"),
        master_secret=master_secret or jwt_secret,
    )
    queue = task_queue or BackgroundTaskQueue(
        redis_url=os.getenv("REDIS_URL"),
        db_path=os.getenv("ARA_JOBS_DB", "data/ara_jobs.sqlite"),
        in_process=(
            in_process_execution
            if in_process_execution is not None
            else os.getenv("ARA_IN_PROCESS_QUEUE", "1") == "1"
        ),
    )

    def _authenticate(authorization: Optional[str]) -> Dict[str, Any]:
        token = _extract_bearer_token(authorization)
        claims = jwt_mgr.verify_jwt_token(token)
        if not claims.get("org_id"):
            raise ValueError("JWT token missing workspace org_id claim")
        return claims

    def _authorize_job(job: Optional[Dict[str, Any]], claims: Dict[str, Any]) -> Dict[str, Any]:
        if not job:
            raise LookupError("Job not found")
        if job.get("org_id") != claims.get("org_id"):
            raise PermissionError("Access denied: job belongs to another workspace")
        return job

    def _run_job_handler(job_spec: Dict[str, Any], on_event=None) -> Dict[str, Any]:
        return execute_research_job(
            job_spec,
            on_event=on_event,
            orchestrator_factory=orchestrator_factory,
        )

    try:
        from fastapi import FastAPI, HTTPException, Header
        from fastapi.responses import StreamingResponse

        app = FastAPI(
            title="ARA — Autonomous Research Agent API",
            description="Asynchronous FastAPI backend with Pydantic structured extraction, durable background job queue, tenant isolation, and Server-Sent Events (SSE) progress streaming.",
            version="2.0.0",
        )

        @app.get("/api/health", tags=["System"])
        async def health_check() -> Dict[str, Any]:
            return {"status": "ok", "engine": "fastapi", "version": "2.0.0"}

        @app.post("/api/jobs", response_model=ResearchJobStatusResponse, tags=["Research"])
        async def submit_research_job(
            req: ResearchRunRequest,
            authorization: Optional[str] = Header(default=None),
        ) -> Dict[str, Any]:
            try:
                claims = _authenticate(authorization)
            except ValueError as err:
                raise HTTPException(status_code=401, detail=str(err))

            caller_org = claims["org_id"]
            if req.org_id and req.org_id != caller_org:
                raise HTTPException(status_code=403, detail="Cannot submit job for another workspace")

            if queue.in_process:
                job_id = queue.enqueue(
                    _run_job_handler,
                    {"topic": req.topic, "org_id": caller_org, "user_id": claims.get("sub"), "research_mode": req.research_mode},
                    topic=req.topic,
                    org_id=caller_org,
                    user_id=claims.get("sub"),
                    research_mode=req.research_mode or "AUTONOMOUS",
                )
            else:
                job_id = queue.enqueue_job_spec(
                    topic=req.topic,
                    org_id=caller_org,
                    user_id=claims.get("sub"),
                    research_mode=req.research_mode or "AUTONOMOUS",
                )
            return queue.get_job(job_id)

        @app.get("/api/jobs/{job_id}", response_model=ResearchJobStatusResponse, tags=["Research"])
        async def get_job_status(
            job_id: str,
            authorization: Optional[str] = Header(default=None),
        ) -> Dict[str, Any]:
            try:
                claims = _authenticate(authorization)
                job = _authorize_job(queue.get_job(job_id), claims)
            except ValueError as err:
                raise HTTPException(status_code=401, detail=str(err))
            except LookupError as err:
                raise HTTPException(status_code=404, detail=str(err))
            except PermissionError as err:
                raise HTTPException(status_code=403, detail=str(err))
            return job

        @app.get("/api/jobs/{job_id}/report", tags=["Research"])
        async def get_job_report(
            job_id: str,
            authorization: Optional[str] = Header(default=None),
        ) -> Dict[str, Any]:
            try:
                claims = _authenticate(authorization)
                job = _authorize_job(queue.get_job(job_id), claims)
            except ValueError as err:
                raise HTTPException(status_code=401, detail=str(err))
            except LookupError as err:
                raise HTTPException(status_code=404, detail=str(err))
            except PermissionError as err:
                raise HTTPException(status_code=403, detail=str(err))

            if job["status"] != "completed":
                raise HTTPException(status_code=409, detail=f"Job is {job['status']}, report not ready")
            return {"job_id": job_id, "org_id": job["org_id"], "result": job.get("result")}

        @app.get("/api/stream/{job_id}", tags=["Streaming"])
        async def stream_job_progress(
            job_id: str,
            authorization: Optional[str] = Header(default=None),
        ):
            try:
                claims = _authenticate(authorization)
                _authorize_job(queue.get_job(job_id), claims)
            except ValueError as err:
                raise HTTPException(status_code=401, detail=str(err))
            except LookupError as err:
                raise HTTPException(status_code=404, detail=str(err))
            except PermissionError as err:
                raise HTTPException(status_code=403, detail=str(err))

            return StreamingResponse(
                queue.stream_sse(job_id),
                media_type="text/event-stream",
            )

        return app

    except ImportError:
        class FastAPIAdapter:
            title = "ARA — Autonomous Research Agent API"
            version = "2.0.0"

            def __init__(self):
                self.queue = queue
                self.workspace_mgr = ws_mgr
                self.jwt_mgr = jwt_mgr

            def openapi(self) -> Dict[str, Any]:
                return {
                    "openapi": "3.1.0",
                    "info": {"title": self.title, "version": self.version},
                    "paths": {
                        "/api/health": {"get": {"summary": "Health Check"}},
                        "/api/jobs": {"post": {"summary": "Enqueue Background Research Run"}},
                        "/api/jobs/{job_id}": {"get": {"summary": "Get Background Job Status"}},
                        "/api/jobs/{job_id}/report": {"get": {"summary": "Get Completed Job Report"}},
                        "/api/stream/{job_id}": {"get": {"summary": "Stream Server-Sent Events (SSE)"}},
                    },
                }

            def submit_job(self, req: ResearchRunRequest, bearer_token: Optional[str] = None) -> Dict[str, Any]:
                claims = _authenticate(f"Bearer {bearer_token}" if bearer_token else None)
                caller_org = claims["org_id"]
                if req.org_id and req.org_id != caller_org:
                    raise PermissionError("Cannot submit job for another workspace")
                jid = self.queue.enqueue(
                    _run_job_handler,
                    {"topic": req.topic, "org_id": caller_org, "user_id": claims.get("sub"), "research_mode": req.research_mode},
                    topic=req.topic,
                    org_id=caller_org,
                    user_id=claims.get("sub"),
                    research_mode=req.research_mode or "AUTONOMOUS",
                )
                return self.queue.get_job(jid)

            def get_job(self, job_id: str, bearer_token: Optional[str] = None) -> Dict[str, Any]:
                claims = _authenticate(f"Bearer {bearer_token}" if bearer_token else None)
                return _authorize_job(self.queue.get_job(job_id), claims)

            def stream_job_sse(self, job_id: str, bearer_token: Optional[str] = None):
                claims = _authenticate(f"Bearer {bearer_token}" if bearer_token else None)
                _authorize_job(self.queue.get_job(job_id), claims)
                return self.queue.stream_sse(job_id)

        return FastAPIAdapter()


def get_asgi_app():
    return create_fastapi_app()

