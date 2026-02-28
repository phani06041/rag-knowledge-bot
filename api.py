"""
api.py — FastAPI server for the RAG system
Endpoints: query, ingest, file upload, admin instructions, stats, streaming
"""

import os
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_engine import RAGEngine

load_dotenv()

app = FastAPI(title="RAG Knowledge Bot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single engine instance (shared across requests)
engine = RAGEngine()

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me-in-production")
KNOWLEDGE_FOLDER = Path(os.getenv("KNOWLEDGE_FOLDER", "./knowledge_base"))


# ─────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────
def verify_admin(x_admin_token: str = Header(...)):
    if x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid admin token")
    return True


# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"
    skip_cache: bool = False
    file_filter: str = None  # if set, only search this file

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    cached: bool

class InstructionRequest(BaseModel):
    instruction: str
    session_id: str = "default"

class IngestUrlRequest(BaseModel):
    file_path: str  # Absolute path on server (for folder-connected usage)


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "RAG Bot is running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", **engine.get_stats()}


# ── QUERY ─────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    result = engine.query(
        question=req.question,
        session_id=req.session_id,
        skip_cache=req.skip_cache,
        file_filter=req.file_filter
    )
    return QueryResponse(**result)


# ── UPLOAD FILE (auto-ingested) ────────────────
@app.post("/upload")
async def upload_file(file: UploadFile = File(...), _=Depends(verify_admin)):
    """Upload a PDF/TXT/DOCX — it's saved to the knowledge folder and ingested."""
    allowed = {".pdf", ".txt", ".docx"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported type. Allowed: {allowed}")

    dest = KNOWLEDGE_FOLDER / file.filename
    KNOWLEDGE_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = engine.ingest_file(str(dest))
    return result


# ── INGEST A SPECIFIC FILE PATH ────────────────
@app.post("/ingest")
def ingest_path(req: IngestUrlRequest, _=Depends(verify_admin)):
    """Ingest a file already present on the server by path."""
    if not Path(req.file_path).exists():
        raise HTTPException(404, "File not found")
    return engine.ingest_file(req.file_path)


# ── ADMIN INSTRUCTION ──────────────────────────
@app.post("/instruct")
def instruct(req: InstructionRequest, _=Depends(verify_admin)):
    """Owner sends a new instruction to a session (e.g. 'Always respond in Spanish')."""
    return engine.add_instruction(req.instruction, req.session_id)


# ── CLEAR SESSION ──────────────────────────────
@app.delete("/session/{session_id}")
def clear_session(session_id: str, _=Depends(verify_admin)):
    engine.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


# ── STATS ──────────────────────────────────────
@app.get("/stats")
def stats(_=Depends(verify_admin)):
    return engine.get_stats()


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=int(os.getenv("API_PORT", 8000)), reload=True)
