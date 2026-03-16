"""FastAPI application for the LLM Orchestra system."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, UploadFile, File

from app.document_parser import parse_document
from app.models.schemas import DiscussionRequest, ExportFormat
from app.orchestra import get_discussion, list_discussions, run_discussion
from app.transcript import export_transcript

app = FastAPI(
    title="LLM Orchestra",
    description=(
        "Multi-model AI discussion system. Orchestrates structured debates "
        "between GPT-4, Claude, and Gemini with document analysis, web search, "
        "and consensus synthesis."
    ),
    version="0.1.0",
)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}


@app.post("/discuss")
async def start_discussion(request: DiscussionRequest):
    """Start a multi-model discussion on a topic.

    Models take turns analyzing the topic in round-robin fashion,
    building on each other's points. Returns the complete discussion
    with consensus summary.
    """
    discussion = await run_discussion(request)
    return discussion.model_dump()


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to extract text for discussion context.

    Supports PDF, DOCX, TXT, MD, CSV, HTML.
    Returns extracted text that can be passed to /discuss.
    """
    content = await file.read()
    doc = parse_document(file.filename or "document", content)
    return doc.model_dump()


@app.get("/transcript/{discussion_id}")
async def get_transcript(discussion_id: str, format: ExportFormat = ExportFormat.MARKDOWN):
    """Export a discussion transcript.

    Formats: md (Markdown), json, txt (plain text).
    """
    discussion = get_discussion(discussion_id)
    if not discussion:
        raise HTTPException(status_code=404, detail="Discussion not found")

    transcript = export_transcript(discussion, format)
    return {"discussion_id": discussion_id, "format": format.value, "content": transcript}


@app.get("/discussions")
async def get_discussions():
    """List all discussions with metadata."""
    return {"discussions": list_discussions()}
