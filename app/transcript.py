"""Transcript management and export in multiple formats."""

from __future__ import annotations

import json
from datetime import datetime

from app.models.schemas import Discussion, ExportFormat


def export_transcript(discussion: Discussion, fmt: ExportFormat = ExportFormat.MARKDOWN) -> str:
    """Export a discussion transcript in the specified format."""
    if fmt == ExportFormat.MARKDOWN:
        return _to_markdown(discussion)
    elif fmt == ExportFormat.JSON:
        return _to_json(discussion)
    elif fmt == ExportFormat.TEXT:
        return _to_text(discussion)
    else:
        raise ValueError(f"Unknown format: {fmt}")


def _to_markdown(d: Discussion) -> str:
    lines = [
        f"# Discussion: {d.topic}",
        f"",
        f"**ID**: {d.id}",
        f"**Models**: {', '.join(d.models)}",
        f"**Rounds**: {d.num_rounds}",
        f"**Started**: {d.created_at.isoformat()}",
        f"**Status**: {d.status}",
        f"",
        f"---",
        f"",
    ]

    current_round = 0
    for msg in d.messages:
        if msg.round_num != current_round:
            current_round = msg.round_num
            lines.append(f"## Round {current_round}")
            lines.append("")

        lines.append(f"### {msg.model}")
        lines.append(f"*{msg.timestamp.strftime('%H:%M:%S')}*")
        if msg.web_search_used:
            lines.append(f"*Web search: \"{msg.search_query}\"*")
        lines.append("")
        lines.append(msg.content)
        lines.append("")

    if d.consensus:
        lines.append("---")
        lines.append("")
        lines.append("## Consensus")
        lines.append("")
        lines.append(d.consensus.summary)
        lines.append("")
        lines.append("### Key Agreements")
        for a in d.consensus.key_agreements:
            lines.append(f"- {a}")
        lines.append("")
        lines.append("### Key Disagreements")
        for da in d.consensus.key_disagreements:
            lines.append(f"- {da}")
        lines.append("")
        lines.append("### Conclusions")
        for c in d.consensus.conclusions:
            lines.append(f"- {c}")
        lines.append("")
        lines.append(f"**Confidence**: {d.consensus.confidence}")
        lines.append(f"**Synthesized by**: {d.consensus.synthesized_by}")

    return "\n".join(lines)


def _to_json(d: Discussion) -> str:
    return json.dumps(d.model_dump(), indent=2, default=str)


def _to_text(d: Discussion) -> str:
    lines = [
        f"DISCUSSION: {d.topic}",
        f"Models: {', '.join(d.models)}",
        f"Rounds: {d.num_rounds}",
        f"{'=' * 60}",
        "",
    ]

    current_round = 0
    for msg in d.messages:
        if msg.round_num != current_round:
            current_round = msg.round_num
            lines.append(f"--- Round {current_round} ---")
            lines.append("")

        lines.append(f"[{msg.model}] ({msg.timestamp.strftime('%H:%M:%S')})")
        lines.append(msg.content)
        lines.append("")

    if d.consensus:
        lines.append("=" * 60)
        lines.append("CONSENSUS")
        lines.append(d.consensus.summary)

    return "\n".join(lines)
