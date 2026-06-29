"""
Stoic — API Server
==================
FastAPI backend that serves the web UI and streams
workflow progress over WebSocket.
"""

import asyncio
from pathlib import Path
from typing import AsyncGenerator
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import sys

sys.path.insert(0, str(Path(__file__).parent))

app = FastAPI(title="Stoic API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve the web UI
app.mount("/app", StaticFiles(directory="stoic_web/dist", html=True), name="static")


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active_connections.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active_connections.remove(ws)

    async def broadcast(self, msg: dict):
        disconnected = []
        for ws in self.active_connections:
            try:
                await ws.send_json(msg)
            except RuntimeError:
                disconnected.append(ws)
        for ws in disconnected:
            self.active_connections.remove(ws)


manager = ConnectionManager()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            goal = data.strip()
            await run_workflow(goal, ws)
    except WebSocketDisconnect:
        manager.disconnect(ws)


async def run_workflow(goal: str, ws: WebSocket):
    """Run a mock workflow and stream updates."""
    steps = [
        ("I(create_agent", "idea"),
        ("code", "code"),
        ("review", "review"),
        ("debug", "debug"),
        ("design", "design"),
    ]
    await ws.send_json({"type": "status", "status": "running", "goal": goal})
    for i, (name, agent) in enumerate(steps, 1):
        await ws.send_json({"type": "step_start", "step": i, "name": name, "agent": agent})
        await asyncio.sleep(0.5)
        await ws.send_json({"type": "step_done", "step": i, "name": name, "time": 0.5})
    await ws.send_json({"type": "done"})


@app.post("/api/workflow")
async def trigger_workflow(data: dict):
    goal = data.get("goal", "")
    return {"status": "started", "goal": goal}


if __name__ == "__main__":
    print("Stoic API Server running at http://localhost:8000")
    print("Web UI at http://localhost:8000/app")
    uvicorn.run(app, host="0.0.0.0", port=8000)
