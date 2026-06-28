import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config import get_config, DATA_DIR
from pillar1_inference.llm_inference import InferenceEngine
from pillar1_inference.anti_sycophancy import AntiSycophancyLayer
from pillar2_memory.memory_engine import MemoryManager
from pydantic import BaseModel
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engines
print("Loading StoicLM Engines...")
config = get_config()
anti_sycophancy = AntiSycophancyLayer(config.anti_sycophancy)
engine = InferenceEngine(config, anti_sycophancy)
engine.load_model()
memory = MemoryManager(config, engine)
print("Engines Loaded!")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    # Init session if needed
    if memory.current_session_id is None:
        memory.start_session()
        
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            user_msg = payload.get("message", "")
            
            system_context = memory.get_context_for_prompt()
            memory.ingest_message("user", user_msg)
            
            await websocket.send_json({"type": "status", "message": "Thinking..."})
            
            # Use real-time streaming
            messages = memory._message_buffer
            
            full_response = ""
            for chunk in engine.chat_streaming(messages, system_prompt=system_context):
                full_response += chunk
                await websocket.send_json({"type": "chunk", "message": chunk})
                # Yield control to the event loop
                await asyncio.sleep(0.01)
                
            memory.ingest_message("assistant", full_response)
            await websocket.send_json({"type": "done"})
            
    except WebSocketDisconnect:
        print("Client disconnected")

class FeedbackRequest(BaseModel):
    prompt: str
    chosen: str
    rejected: str

@app.post("/api/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Log user feedback for Continuous Learning (DPO)."""
    dataset_dir = DATA_DIR / "dpo_datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = dataset_dir / "anti_sycophancy_pairs.jsonl"
    
    pair = {
        "prompt": request.prompt,
        "chosen": request.chosen,
        "rejected": request.rejected
    }
    
    with open(dataset_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        
    print(f"[DPO] Logged new preference pair to {dataset_path}")
    return {"status": "success", "message": "Feedback logged for continuous learning!"}

# ── Daemon API ──────────────────────────────────────────────────────────
from stoic_daemon import StoicDaemon
from tools.tool_registry import ToolRegistry

registry = ToolRegistry()
registry.register_defaults()
daemon = StoicDaemon(engine=engine, registry=registry)

class DaemonJobRequest(BaseModel):
    name: str
    goal: str
    interval_minutes: int = 60

@app.post("/api/daemon/start")
async def daemon_start():
    """Start the background daemon."""
    if not daemon._running:
        daemon.start(blocking=False)
    return {"status": "running"}

@app.post("/api/daemon/stop")
async def daemon_stop():
    """Stop the background daemon."""
    daemon.stop()
    return {"status": "stopped"}

@app.get("/api/daemon/status")
async def daemon_status():
    """Get current daemon status."""
    return daemon.get_status()

@app.post("/api/daemon/add-job")
async def daemon_add_job(request: DaemonJobRequest):
    """Add a recurring autonomous job."""
    daemon.add_job(name=request.name, goal=request.goal, interval_minutes=request.interval_minutes)
    return {"status": "success", "message": f"Job '{request.name}' added."}

@app.post("/api/daemon/watch")
async def daemon_add_watch(directory: str = "C:/Users/HP/Downloads"):
    """Add a file-watcher to auto-organize a directory."""
    daemon.add_file_watcher(directory, organize=True)
    return {"status": "success", "message": f"Watching {directory}"}

@app.get("/api/daemon/notifications")
async def daemon_notifications():
    """Poll for proactive notifications from the daemon."""
    return daemon.get_notifications()

# ── Tool Creator API ────────────────────────────────────────────────────
from tools.tool_creator import ToolCreator

tool_creator = ToolCreator(inference_engine=engine, registry=registry)

class CreateToolRequest(BaseModel):
    name: str
    purpose: str
    hints: str = ""

@app.post("/api/tools/create")
async def create_tool(request: CreateToolRequest):
    """Self-Improvement: Ask StoicLM to write a brand new tool for itself."""
    result = tool_creator.create_tool(name=request.name, purpose=request.purpose, hints=request.hints)
    return result

@app.get("/api/tools/list")
async def list_tools():
    """List all registered tools."""
    return registry.list_tools()

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
