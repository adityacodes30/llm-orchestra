"""Web search integration for fact verification during discussions."""

from __future__ import annotations

import httpx


async def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Search the web using DuckDuckGo instant answer API.

    Returns a list of results with title, url, and snippet.
    In production, this could use a more robust search API.
    """
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1},
            )
            data = resp.json()

        results = []

        # Abstract (instant answer)
        if data.get("Abstract"):
            results.append(
                {
                    "title": data.get("Heading", ""),
                    "url": data.get("AbstractURL", ""),
                    "snippet": data["Abstract"][:500],
                }
            )

        # Related topics
        for topic in data.get("RelatedTopics", [])[:max_results]:
            if isinstance(topic, dict) and "Text" in topic:
                results.append(
                    {
                        "title": topic.get("Text", "")[:100],
                        "url": topic.get("FirstURL", ""),
                        "snippet": topic.get("Text", "")[:300],
                    }
                )

        return results[:max_results]
    except Exception:
        return [{"title": "Search unavailable", "url": "", "snippet": "Web search failed"}]


def format_search_results(results: list[dict]) -> str:
    """Format search results as text for model context."""
    if not results:
        return "No search results found."

    parts = ["Web Search Results:"]
    for i, r in enumerate(results, 1):
        parts.append(f"\n{i}. {r['title']}")
        if r["url"]:
            parts.append(f"   Source: {r['url']}")
        parts.append(f"   {r['snippet']}")

    return "\n".join(parts)
