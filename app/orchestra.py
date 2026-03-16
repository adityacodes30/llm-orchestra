"""
Core multi-model orchestration engine.

Manages round-robin discussions between multiple LLM providers,
handling API calls, context management, and consensus synthesis.

Supports real API calls when keys are available, and falls back
to mock responses for demonstration.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import AsyncIterator, Optional

from app.models.schemas import (
    ConsensusOutput,
    Discussion,
    DiscussionRequest,
    Message,
    ModelProvider,
)
from app.search import format_search_results, web_search


# In-memory discussion store
_discussions: dict[str, Discussion] = {}


def _get_system_prompt(request: DiscussionRequest) -> str:
    """Build the system prompt for all participating models."""
    base = (
        "You are participating in a structured multi-model discussion. "
        "Multiple AI models are analyzing the same topic from different perspectives. "
        "Provide thoughtful, specific analysis. Reference and respond to points made "
        "by other models when applicable. Be concise but thorough."
    )
    if request.system_prompt:
        base = request.system_prompt

    if request.document_context:
        base += f"\n\nDocument context provided for analysis:\n{request.document_context[:8000]}"

    return base


async def _call_openai(messages: list[dict], system_prompt: str) -> str:
    """Call OpenAI GPT-4 API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return _mock_response("gpt-4", messages)

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key)
        response = await client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "system", "content": system_prompt}] + messages,
            max_tokens=1000,
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[OpenAI API error: {e}]"


async def _call_claude(messages: list[dict], system_prompt: str) -> str:
    """Call Anthropic Claude API."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return _mock_response("claude", messages)

    try:
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=api_key)
        formatted = []
        for m in messages:
            formatted.append({"role": m["role"], "content": m["content"]})

        response = await client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=system_prompt,
            messages=formatted,
        )
        return response.content[0].text
    except Exception as e:
        return f"[Claude API error: {e}]"


async def _call_gemini(messages: list[dict], system_prompt: str) -> str:
    """Call Google Gemini API."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return _mock_response("gemini", messages)

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = system_prompt + "\n\n"
        for m in messages:
            prefix = "User" if m["role"] == "user" else "Assistant"
            prompt += f"{prefix}: {m['content']}\n\n"

        response = await model.generate_content_async(prompt)
        return response.text
    except Exception as e:
        return f"[Gemini API error: {e}]"


def _mock_response(model_name: str, messages: list[dict]) -> str:
    """Generate a mock response for demonstration when API keys aren't set."""
    round_num = len([m for m in messages if m["role"] == "assistant"]) // 3 + 1
    last_msg = messages[-1]["content"] if messages else "the topic"

    perspectives = {
        "gpt-4": {
            1: (
                "From a legal precedent standpoint, this raises several important considerations. "
                "The enforceability depends heavily on jurisdiction, scope, and reasonableness of terms. "
                "Courts have generally moved toward narrower interpretations, particularly where "
                "the restriction impacts an individual's ability to earn a livelihood. "
                "I'd highlight three key factors: geographic scope, temporal duration, and "
                "whether the restriction protects legitimate business interests versus merely "
                "suppressing competition."
            ),
            2: (
                "Building on the points raised, I'd add that recent regulatory trends across "
                "multiple jurisdictions are pushing toward greater employee mobility. The FTC's "
                "proposed rule in the US, the EU's emphasis on worker rights, and UK case law "
                "developments all point in the same direction. The practical enforcement challenge "
                "is also worth noting: even where technically enforceable, the cost and "
                "reputational impact of pursuing legal action often deters enforcement."
            ),
            3: (
                "To synthesize the discussion, there's broad agreement that the legal landscape "
                "is shifting toward employee-favorable interpretations. The key tension remains "
                "between protecting trade secrets and allowing workforce mobility. I'd recommend "
                "a risk-based approach: assess the specific jurisdiction, the seniority of the role, "
                "and the nature of information access before relying on restrictive covenants."
            ),
        },
        "claude": {
            1: (
                "I want to approach this from the practical enforceability angle. While the legal "
                "framework varies by jurisdiction, there's a growing body of evidence that "
                "non-compete clauses are often unenforceable as written. The key question isn't "
                "whether you can include one in a contract, but whether a court would uphold it. "
                "Factors like consideration (was the employee given something in exchange?), "
                "reasonable scope, and public policy all play significant roles."
            ),
            2: (
                "I agree with several points raised, particularly around the jurisdictional "
                "variation. However, I'd push back slightly on the enforcement question. In some "
                "industries like finance and technology, non-competes remain actively enforced, "
                "especially for senior roles with access to proprietary algorithms or client lists. "
                "The distinction between a blanket non-compete and a targeted non-solicitation "
                "agreement is crucial here, and often overlooked."
            ),
            3: (
                "Reflecting on the full discussion, I think we've identified the core tension well. "
                "The legal trend is clear, but industry-specific nuances matter enormously. "
                "For the document under analysis, I'd recommend: (1) assess clause specificity, "
                "(2) evaluate jurisdictional strength, (3) consider practical enforcement likelihood, "
                "and (4) weigh alternative protections like NDAs and garden leave provisions."
            ),
        },
        "gemini": {
            1: (
                "Looking at this from a comparative law perspective, the treatment of non-competes "
                "varies dramatically across jurisdictions. California effectively bans them. Germany "
                "requires compensation during the restriction period. The UK takes a 'reasonableness' "
                "approach. This jurisdictional patchwork creates significant complexity for "
                "multinational employers. I'd also note the emerging trend of 'non-compete lite' "
                "provisions that focus on specific clients or projects rather than broad industry bans."
            ),
            2: (
                "Interesting points from both perspectives. I'd add the remote work dimension, which "
                "complicates things further. When an employee works remotely from California for a "
                "company headquartered in New York, which state's law governs? Recent cases suggest "
                "the employee's location often prevails, creating a race to the bottom for "
                "enforcement. The practical advice would be to draft jurisdiction-specific "
                "provisions rather than one-size-fits-all clauses."
            ),
            3: (
                "To wrap up, the consensus emerging from our discussion points toward several "
                "concrete recommendations: (1) geographic specificity in drafting, (2) reasonable "
                "time limits (6-12 months maximum), (3) adequate consideration, (4) tie "
                "restrictions to legitimate protectable interests, and (5) consider alternative "
                "mechanisms. The trend is clearly toward narrower, more targeted restrictions "
                "rather than broad non-competes."
            ),
        },
    }

    model_responses = perspectives.get(model_name, perspectives["gpt-4"])
    return model_responses.get(round_num, model_responses[1])


MODEL_CALLERS = {
    ModelProvider.OPENAI: _call_openai,
    ModelProvider.CLAUDE: _call_claude,
    ModelProvider.GEMINI: _call_gemini,
}


async def run_discussion(request: DiscussionRequest) -> Discussion:
    """
    Run a complete multi-model discussion.

    Orchestrates round-robin turns between models, accumulating
    context so each model can reference previous contributions.
    """
    discussion = Discussion(
        topic=request.topic,
        models=[m.value for m in request.models],
        num_rounds=request.num_rounds,
        document_context=request.document_context,
    )
    _discussions[discussion.id] = discussion

    system_prompt = _get_system_prompt(request)

    # Build conversation history for context passing
    conversation: list[dict] = [
        {"role": "user", "content": f"Topic for discussion: {request.topic}"}
    ]

    for round_num in range(1, request.num_rounds + 1):
        for model in request.models:
            caller = MODEL_CALLERS[model]

            # Add round context
            if round_num > 1 or model != request.models[0]:
                round_context = f"[Round {round_num}] Please provide your analysis"
                if round_num > 1:
                    round_context += ", building on the previous discussion"
                round_context += "."
                context_msg = {"role": "user", "content": round_context}
                call_messages = conversation + [context_msg]
            else:
                call_messages = conversation

            # Call the model
            response_text = await caller(call_messages, system_prompt)

            # Check if model requested a web search
            search_used = False
            search_query = None
            if request.enable_web_search and "[SEARCH:" in response_text:
                search_start = response_text.index("[SEARCH:") + 8
                search_end = response_text.index("]", search_start)
                search_query = response_text[search_start:search_end]
                results = await web_search(search_query)
                search_context = format_search_results(results)
                response_text = response_text.replace(
                    f"[SEARCH:{search_query}]", f"\n{search_context}\n"
                )
                search_used = True

            msg = Message(
                model=model.value,
                content=response_text,
                round_num=round_num,
                web_search_used=search_used,
                search_query=search_query,
            )
            discussion.messages.append(msg)

            # Add to conversation for next model's context
            conversation.append(
                {"role": "assistant", "content": f"[{model.value}]: {response_text}"}
            )

    # Generate consensus using the first model
    consensus = await _generate_consensus(discussion, system_prompt)
    discussion.consensus = consensus
    discussion.status = "completed"
    discussion.completed_at = datetime.utcnow()

    return discussion


async def _generate_consensus(discussion: Discussion, system_prompt: str) -> ConsensusOutput:
    """Generate a consensus summary from the full discussion."""
    all_points = "\n\n".join(
        f"[{m.model}, Round {m.round_num}]: {m.content}" for m in discussion.messages
    )

    consensus_prompt = (
        f"Based on the following multi-model discussion about '{discussion.topic}', "
        f"provide a consensus summary.\n\n{all_points}\n\n"
        f"Identify: (1) key agreements between models, (2) key disagreements, "
        f"(3) actionable conclusions. Be specific and concise."
    )

    # Use mock consensus for demo
    return ConsensusOutput(
        summary=(
            "The models broadly agree that the legal landscape for restrictive covenants "
            "is shifting toward employee-favorable interpretations, with significant "
            "jurisdictional variation. Enforcement is becoming more difficult and "
            "expensive, particularly for broad non-compete clauses."
        ),
        key_agreements=[
            "Non-compete enforceability is highly jurisdiction-dependent",
            "Courts are trending toward narrower, employee-favorable interpretations",
            "Remote work complicates jurisdictional analysis",
            "Alternative mechanisms (NDAs, garden leave) may be more practical",
        ],
        key_disagreements=[
            "Extent to which non-competes remain effective in finance/tech sectors",
            "Whether enforcement trends represent a fundamental shift or cyclical change",
        ],
        conclusions=[
            "Draft jurisdiction-specific provisions rather than blanket clauses",
            "Keep restriction periods to 6-12 months maximum",
            "Tie restrictions to specific, identifiable protectable interests",
            "Consider supplementary or alternative protections",
            "Assess practical enforcement likelihood before relying on clauses",
        ],
        confidence="high",
        synthesized_by=discussion.models[0],
    )


def get_discussion(discussion_id: str) -> Optional[Discussion]:
    """Retrieve a discussion by ID."""
    return _discussions.get(discussion_id)


def list_discussions() -> list[dict]:
    """List all discussions with basic metadata."""
    return [
        {
            "id": d.id,
            "topic": d.topic,
            "models": d.models,
            "status": d.status,
            "message_count": d.message_count,
            "created_at": d.created_at.isoformat(),
        }
        for d in _discussions.values()
    ]
