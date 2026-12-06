"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .graph import Matcher
from .llm import build_llm
from .store import build_store
from .text import extract_text

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 60_000
UI_PATH = Path(__file__).with_name("ui.html")


def create_matcher(settings: Settings) -> Matcher:
    llm = build_llm(settings)
    model = settings.gemini_embed_model if llm.name == "gemini" else "rule-based"
    signature = f"{llm.name}:{model}:{settings.embed_dim}:{settings.chunk_words}"
    store = build_store(settings.database_url, settings.embed_dim, settings.store_path, signature)
    return Matcher(store, llm, settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "matcher", None) is None:
        app.state.matcher = create_matcher(get_settings())
    yield


app = FastAPI(
    title="JD Match Agent",
    description="Agentic RAG that matches resumes to job descriptions and shows its evidence.",
    version="0.1.0",
    lifespan=lifespan,
)


def matcher(request: Request) -> Matcher:
    return request.app.state.matcher


class TextDoc(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class JobIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    company: str = Field(default="", max_length=200)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class MatchIn(BaseModel):
    job_id: str
    resume_ids: list[str] | None = None


class GridIn(BaseModel):
    job_ids: list[str] | None = None
    resume_ids: list[str] | None = None


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    kind: str | None = Field(default=None, pattern="^(resume|job)$")


def _ingest(m: Matcher, kind: str, name: str, text: str, meta: dict | None = None) -> dict:
    try:
        return m.ingest(kind, name, text, meta).summary()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui() -> str:
    return UI_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health(m: Matcher = Depends(matcher)) -> dict:
    return {
        "status": "ok",
        "llm_provider": m.llm.name,
        "store": m.store.name,
        "resumes": len(m.store.list_documents("resume")),
        "jobs": len(m.store.list_documents("job")),
        "chunks": m.store.count_chunks(),
    }


@app.post("/resumes", status_code=201)
async def upload_resume(file: UploadFile = File(...), m: Matcher = Depends(matcher)) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 5 MB.")
    try:
        text = extract_text(file.filename or "", data)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - parser errors on damaged files
        raise HTTPException(status_code=422, detail=f"Could not read the file: {exc}") from exc
    return _ingest(m, "resume", file.filename or "resume", text[:MAX_TEXT_CHARS])


@app.post("/resumes/text", status_code=201)
def add_resume_text(body: TextDoc, m: Matcher = Depends(matcher)) -> dict:
    return _ingest(m, "resume", body.name, body.text)


@app.post("/jobs", status_code=201)
def add_job(body: JobIn, m: Matcher = Depends(matcher)) -> dict:
    name = f"{body.title} @ {body.company}" if body.company else body.title
    return _ingest(m, "job", name, body.text, {"title": body.title, "company": body.company})


@app.get("/resumes")
def list_resumes(m: Matcher = Depends(matcher)) -> list[dict]:
    return [d.summary() for d in m.store.list_documents("resume")]


@app.get("/jobs")
def list_jobs(m: Matcher = Depends(matcher)) -> list[dict]:
    return [d.summary() for d in m.store.list_documents("job")]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, m: Matcher = Depends(matcher)) -> None:
    if not m.store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")


@app.post("/match")
def match(body: MatchIn, m: Matcher = Depends(matcher)) -> dict:
    """Rank resumes for one job, with per-requirement evidence."""
    try:
        return m.match_job(body.job_id, body.resume_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc


@app.post("/match/grid")
def match_grid(body: GridIn, m: Matcher = Depends(matcher)) -> dict:
    """Score every job against every resume and name the best resume per job."""
    job_ids = body.job_ids or [d.id for d in m.store.list_documents("job")]
    rows = []
    try:
        for job_id in job_ids:
            ranked = m.match_job(job_id, body.resume_ids)
            rows.append(
                {
                    "job_id": ranked["job_id"],
                    "job_name": ranked["job_name"],
                    "best_resume": ranked["best_resume"],
                    "scores": {r["resume_name"]: r["score"] for r in ranked["results"]},
                    "top_missing_keywords": (
                        ranked["results"][0]["missing_keywords"][:8] if ranked["results"] else []
                    ),
                }
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    return {"grid": rows}


@app.post("/ask")
def ask(body: AskIn, m: Matcher = Depends(matcher)) -> dict:
    """Free-form question over stored resumes and jobs, answered with citations."""
    return m.ask(body.question, body.kind)
