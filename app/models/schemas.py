"""Pydantic models for the LLM Orchestra system."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class ModelProvider(str, Enum):
    OPENAI = "gpt-4"
    CLAUDE = "claude"
    GEMINI = "gemini"


class ExportFormat(str, Enum):
    MARKDOWN = "md"
    JSON = "json"
    TEXT = "txt"


class DiscussionRequest(BaseModel):
    """Request to start a multi-model discussion."""

    topic: str = Field(description="The topic or question to discuss")
    models: list[ModelProvider] = Field(
        default=[ModelProvider.OPENAI, ModelProvider.CLAUDE, ModelProvider.GEMINI],
        description="Models to participate in the discussion",
    )
    num_rounds: int = Field(default=3, ge=1, le=10, description="Number of discussion rounds")
    document_context: Optional[str] = Field(
        default=None, description="Text content from uploaded documents"
    )
    enable_web_search: bool = Field(default=False, description="Allow models to request web searches")
    system_prompt: Optional[str] = Field(
        default=None, description="Custom system prompt for all models"
    )


class Message(BaseModel):
    """A single message in the discussion."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    model: str
    role: str = "assistant"
    content: str
    round_num: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    web_search_used: bool = False
    search_query: Optional[str] = None


class ConsensusOutput(BaseModel):
    """Final consensus summary from the discussion."""

    summary: str
    key_agreements: list[str]
    key_disagreements: list[str]
    conclusions: list[str]
    confidence: str = Field(description="low, medium, or high")
    synthesized_by: str


class Discussion(BaseModel):
    """Complete discussion with all messages and metadata."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    topic: str
    models: list[str]
    num_rounds: int
    messages: list[Message] = Field(default_factory=list)
    consensus: Optional[ConsensusOutput] = None
    document_context: Optional[str] = None
    status: str = "in_progress"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None

    @property
    def message_count(self) -> int:
        return len(self.messages)


class DocumentUpload(BaseModel):
    """Metadata about an uploaded document."""

    filename: str
    content_type: str
    text_content: str
    page_count: Optional[int] = None
    char_count: int = 0
