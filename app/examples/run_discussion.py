"""Example: run a multi-model discussion on a legal topic."""

import asyncio

from app.models.schemas import DiscussionRequest, ExportFormat, ModelProvider
from app.orchestra import run_discussion
from app.transcript import export_transcript


async def main():
    print("=" * 60)
    print("LLM ORCHESTRA - MULTI-MODEL DISCUSSION")
    print("=" * 60)

    request = DiscussionRequest(
        topic="Analyze the enforceability of non-compete clauses in remote work arrangements across different jurisdictions",
        models=[ModelProvider.OPENAI, ModelProvider.CLAUDE, ModelProvider.GEMINI],
        num_rounds=3,
        enable_web_search=False,
    )

    print(f"\nTopic: {request.topic}")
    print(f"Models: {', '.join(m.value for m in request.models)}")
    print(f"Rounds: {request.num_rounds}")
    print("\nStarting discussion...\n")

    discussion = await run_discussion(request)

    # Print the discussion
    current_round = 0
    for msg in discussion.messages:
        if msg.round_num != current_round:
            current_round = msg.round_num
            print(f"\n{'=' * 40}")
            print(f"  ROUND {current_round}")
            print(f"{'=' * 40}")

        print(f"\n[{msg.model}]")
        print(msg.content)

    # Print consensus
    if discussion.consensus:
        print(f"\n{'=' * 60}")
        print("CONSENSUS SUMMARY")
        print(f"{'=' * 60}")
        print(f"\n{discussion.consensus.summary}")
        print(f"\nKey Agreements:")
        for a in discussion.consensus.key_agreements:
            print(f"  + {a}")
        print(f"\nKey Disagreements:")
        for d in discussion.consensus.key_disagreements:
            print(f"  - {d}")
        print(f"\nConclusions:")
        for c in discussion.consensus.conclusions:
            print(f"  > {c}")
        print(f"\nConfidence: {discussion.consensus.confidence}")

    # Export transcript
    md_transcript = export_transcript(discussion, ExportFormat.MARKDOWN)
    print(f"\n--- Markdown transcript ({len(md_transcript)} chars) ready for export ---")
    print(f"Discussion ID: {discussion.id}")


if __name__ == "__main__":
    asyncio.run(main())
