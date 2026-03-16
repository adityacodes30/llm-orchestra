"""Tests for the LLM Orchestra system."""

import asyncio

from app.models.schemas import DiscussionRequest, ExportFormat, ModelProvider
from app.orchestra import run_discussion, get_discussion, list_discussions
from app.transcript import export_transcript
from app.document_parser import parse_document


def test_discussion_runs_to_completion():
    """A discussion with 3 models and 2 rounds should produce 6 messages."""
    request = DiscussionRequest(
        topic="Test topic",
        models=[ModelProvider.OPENAI, ModelProvider.CLAUDE, ModelProvider.GEMINI],
        num_rounds=2,
    )
    discussion = asyncio.run(run_discussion(request))

    assert discussion.status == "completed"
    assert len(discussion.messages) == 6  # 3 models * 2 rounds
    assert discussion.consensus is not None


def test_discussion_message_order():
    """Messages should alternate between models in round-robin order."""
    request = DiscussionRequest(
        topic="Test order",
        models=[ModelProvider.OPENAI, ModelProvider.CLAUDE, ModelProvider.GEMINI],
        num_rounds=1,
    )
    discussion = asyncio.run(run_discussion(request))

    assert discussion.messages[0].model == "gpt-4"
    assert discussion.messages[1].model == "claude"
    assert discussion.messages[2].model == "gemini"


def test_discussion_retrieval():
    """Discussions should be retrievable by ID."""
    request = DiscussionRequest(topic="Retrieve test", num_rounds=1)
    discussion = asyncio.run(run_discussion(request))

    retrieved = get_discussion(discussion.id)
    assert retrieved is not None
    assert retrieved.topic == "Retrieve test"


def test_list_discussions():
    """list_discussions should return metadata for all discussions."""
    discussions = list_discussions()
    assert isinstance(discussions, list)
    assert len(discussions) > 0
    assert "id" in discussions[0]
    assert "topic" in discussions[0]


def test_transcript_export_markdown():
    """Markdown export should contain topic and model names."""
    request = DiscussionRequest(topic="Export test", num_rounds=1)
    discussion = asyncio.run(run_discussion(request))

    md = export_transcript(discussion, ExportFormat.MARKDOWN)
    assert "Export test" in md
    assert "gpt-4" in md
    assert "## Round 1" in md


def test_transcript_export_json():
    """JSON export should be valid JSON."""
    import json

    request = DiscussionRequest(topic="JSON test", num_rounds=1)
    discussion = asyncio.run(run_discussion(request))

    json_str = export_transcript(discussion, ExportFormat.JSON)
    data = json.loads(json_str)
    assert data["topic"] == "JSON test"


def test_transcript_export_text():
    """Text export should contain the topic."""
    request = DiscussionRequest(topic="Text test", num_rounds=1)
    discussion = asyncio.run(run_discussion(request))

    txt = export_transcript(discussion, ExportFormat.TEXT)
    assert "Text test" in txt


def test_document_parser_text():
    """Should parse plain text files."""
    content = b"This is a test document about legal matters."
    doc = parse_document("test.txt", content)
    assert doc.text_content == "This is a test document about legal matters."
    assert doc.char_count == 44


def test_consensus_has_required_fields():
    """Consensus should have summary, agreements, disagreements, and conclusions."""
    request = DiscussionRequest(topic="Consensus test", num_rounds=1)
    discussion = asyncio.run(run_discussion(request))

    c = discussion.consensus
    assert c is not None
    assert len(c.summary) > 0
    assert len(c.key_agreements) > 0
    assert len(c.conclusions) > 0
    assert c.confidence in ("low", "medium", "high")


if __name__ == "__main__":
    test_discussion_runs_to_completion()
    test_discussion_message_order()
    test_discussion_retrieval()
    test_list_discussions()
    test_transcript_export_markdown()
    test_transcript_export_json()
    test_transcript_export_text()
    test_document_parser_text()
    test_consensus_has_required_fields()
    print("All tests passed!")
