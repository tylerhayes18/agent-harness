import httpx

from app.core.tools.base import tool


@tool(
    name="web_search",
    description="Search the web for information. Returns search results as text.",
    tags=["search"],
)
async def web_search(query: str) -> str:
    """Placeholder web search tool. Replace with your preferred search API."""
    async with httpx.AsyncClient() as client:
        # Using DuckDuckGo instant answer API as a free default
        resp = await client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1},
            timeout=10.0,
        )
        data = resp.json()

    results = []
    if data.get("AbstractText"):
        results.append(data["AbstractText"])
    for topic in data.get("RelatedTopics", [])[:5]:
        if isinstance(topic, dict) and "Text" in topic:
            results.append(topic["Text"])

    return "\n\n".join(results) if results else f"No results found for: {query}"
