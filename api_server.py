"""
Stoic — Production API Server
==============================
FastAPI backend that connects to real workflow engine,
streams progress over WebSocket, and serves the web UI.

Features:
- Real workflow execution (not mocked)
- WebSocket progress streaming
- HTTP API for triggering and querying workflows
- Health check and graceful error handling
- Serves built web UI from stoic_web/dist
"""

from __future__ import annotations
import asyncio
import json
import logging
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

sys.path.insert(0, str(Path(__file__).parent))

from workflow import make_app_workflow, fix_code_workflow, design_ui_workflow

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("stoic_api")


# ── Data Models ────────────────────────────────────────────────────────────
@dataclass
class WorkflowState:
    """Tracks the state of a running or completed workflow."""
    id: str
    name: str
    goal: str
    status: str = "pending"  # pending | running | completed | failed
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    results: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)


# ── In-Memory State ──────────────────────────────────────────────────────
active_workflows: dict[str, WorkflowState] = {}


# ── WebSocket Connection Manager ───────────────────────────────────────────
class ConnectionManager:
    """Manages WebSocket clients for real-time streaming."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active_connections.append(ws)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")

    def disconnect(self, ws: WebSocket):
        if ws in self.active_connections:
            self.active_connections.remove(ws)
        logger.info(f"WebSocket disconnected. Remaining: {len(self.active_connections)}")

    async def broadcast(self, msg: dict):
        """Send a message to all connected clients."""
        disconnected: list[WebSocket] = []
        for ws in self.active_connections:
            try:
                await ws.send_json(msg)
            except RuntimeError:
                disconnected.append(ws)
        for ws in disconnected:
            if ws in self.active_connections:
                self.active_connections.remove(ws)

    async def send_personal(self, ws: WebSocket, msg: dict):
        try:
            await ws.send_json(msg)
        except RuntimeError:
            pass


manager = ConnectionManager()


# ── Workflow Runner ─────────────────────────────────────────────────────
def run_workflow(backend_name: str, goal: str, workflow_id: str, result_queue: asyncio.Queue):
    """
    Run a workflow in a background thread and push progress to a queue.
    This is called from within the event loop via run_in_executor.
    """
    try:
        def _progress_callback(step_info: dict):
            result_queue.put_nowait(step_info)

        # Select the workflow
        if backend_name == "fix_code":
            wf = fix_code_workflow()
        elif backend_name == "design_ui":
            wf = design_ui_workflow()
        else:
            wf = make_app_workflow()

        # Override the workflow's print to send progress events
        wf_id = workflow_id
        state = active_workflows.get(wf_id)
        if state:
            state.status = "running"

        # Run the workflow with real-time progress streaming
        results = wf.run(goal, verbose=False, progress_callback=_progress_callback)

        # Store results
        state = active_workflows.get(wf_id)
        if state:
            state.status = "completed"
            state.completed_at = datetime.now()
            state.results = {
                k: v for k, v in results.items() if isinstance(v, str)
            } or {"output": str(results)}

        result_queue.put_nowait({
            "type": "complete",
            "workflow_id": workflow_id,
            "status": "completed",
            "results": {k: v for k, v in results.items() if k != "goal"},
        })

    except Exception as e:
        logger.exception("Workflow failed")
        state = active_workflows.get(workflow_id)
        if state:
            state.status = "failed"
            state.completed_at = datetime.now()
        result_queue.put_nowait({
            "type": "error",
            "workflow_id": workflow_id,
            "error": str(e),
        })


# ── FastAPI App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Stoic API",
    description="Stoic multi-agent AI system — Production API",
    version="0.2.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# CORS for web UI and VS Code
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


# ── HTTP Endpoints ────────────────────────────────────────────────────────
@app.get("/api/health")
async def health_check():
    """Health check — returns system status."""
    return {
        "status": "ok",
        "version": "0.2.0",
        "active_workflows": len([w for w in active_workflows.values() if w.status == "running"]),
        "total_workflows": len(active_workflows),
    }


@app.post("/api/workflow")
async def trigger_workflow(payload: dict):
    """Trigger a workflow (async, returns immediately with ID)."""
    goal = payload.get("goal", "").strip()
    workflow_type = payload.get("type", "make_app")

    if not goal:
        raise HTTPException(status_code=400, detail="No 'goal' provided.")

    wf_id = str(uuid.uuid4())[:8]
    active_workflows[wf_id] = WorkflowState(
        id=wf_id,
        name=workflow_type,
        goal=goal,
        status="running",
    )

    # Spawn background task
    loop = asyncio.get_event_loop()
    result_queue: asyncio.Queue = asyncio.Queue()

    async def _background_runner():
        await loop.run_in_executor(
            None,
            run_workflow,
            workflow_type,
            goal,
            wf_id,
            result_queue,
        )
        # Notify broadcast listeners about completion
        await manager.broadcast({
            "type": "workflow_complete",
            "workflow_id": wf_id,
            "status": "completed",
        })

    asyncio.create_task(_background_runner())

    return {
        "status": "started",
        "workflow_id": wf_id,
        "type": workflow_type,
        "goal": goal,
    }


@app.get("/api/workflow/{workflow_id}")
async def get_workflow(workflow_id: str):
    """Get the status and results of a specific workflow."""
    wf = active_workflows.get(workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail="Workflow not found")

    return {
        "id": wf.id,
        "name": wf.name,
        "goal": wf.goal,
        "status": wf.status,
        "created_at": wf.created_at.isoformat(),
        "completed_at": wf.completed_at.isoformat() if wf.completed_at else None,
        "results": wf.results,
        "steps": wf.steps,
    }


@app.get("/api/workflows")
async def list_workflows():
    """List all workflows."""
    return {
        "workflows": [
            {
                "id": w.id,
                "name": w.name,
                "goal": w.goal[:100],
                "status": w.status,
                "created_at": w.created_at.isoformat(),
            }
            for w in active_workflows.values()
        ]
    }


# ── WebSocket ──────────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            try:
                payload = json.loads(data)
                action = payload.get("action", "run_workflow")
                goal = payload.get("goal", "")

                if action == "run_workflow" and goal:
                    wf_id = str(uuid.uuid4())[:8]
                    active_workflows[wf_id] = WorkflowState(
                        id=wf_id,
                        name="make_app",
                        goal=goal,
                        status="running",
                    )

                    await manager.send_personal(ws, {
                        "type": "started",
                        "workflow_id": wf_id,
                        "goal": goal,
                    })

                    # Run the workflow in the background
                    loop = asyncio.get_event_loop()
                    queue: asyncio.Queue = asyncio.Queue()

                    async def _run():
                        await loop.run_in_executor(None, run_workflow, "make_app", goal, wf_id, queue)
                        # Stream results from queue
                        while True:
                            try:
                                item = await asyncio.wait_for(queue.get(), timeout=1.0)
                                await manager.send_personal(ws, item)
                                if item.get("type") in ("complete", "error"):
                                    break
                            except asyncio.TimeoutError:
                                continue

                    asyncio.create_task(_run())

                else:
                    await manager.send_personal(ws, {
                        "type": "error",
                        "error": f"Unknown action: {action}",
                    })

            except json.JSONDecodeError:
                await manager.send_personal(ws, {
                    "type": "error",
                    "error": "Invalid JSON payload",
                })

    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception as e:
        logger.exception("WebSocket error")
        manager.disconnect(ws)


# ── Serve Web UI ─────────────────────────────────────────────────────────
dist_dir = Path(__file__).parent / "stoic_web" / "dist"
if dist_dir.exists():
    app.mount("/app", StaticFiles(directory=str(dist_dir), html=True), name="static")
    @app.get("/", response_class=HTMLResponse)
    async def serve_root():
        return HTMLResponse(content=(dist_dir / "index.html").read_text(), status_code=200)
else:
    @app.get("/")
    async def root():
        return {"message": "Stoic API. Visit /app for the web UI.", "docs": "/api/docs"}


# ── Main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  S T O I C  —  API Server v0.2.0 (Production)")
    print("  Endpoints:")
    print("    GET  /api/health")
    print("    POST /api/workflow        {type, goal}")
    print("    GET  /api/workflow/{id}")
    print("    GET  /api/workflows")
    print("    WS   /ws")
    if dist_dir.exists():
        print("    Root  /app  (Web UI)")
    print("  Docs: /api/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
