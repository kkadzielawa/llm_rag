from __future__ import annotations

import requests
from bs4 import BeautifulSoup
from config import Settings
from observability import Observability
from utils import truncate_text


def web_search(
    query: str,
    settings: Settings,
    observability: Observability,
    parent_observation: object | None = None,
) -> str:
    with observability.span(
        parent_observation,
        name="web_search",
        as_type="tool",
        input={"query": query, "provider": settings.web_search_provider},
    ) as span:
        if not settings.web_search_enabled or settings.web_search_provider == "disabled":
            return "Web search is disabled."

        try:
            url = "https://lite.duckduckgo.com/lite/"
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.post(
                url,
                headers=headers,
                data={"q": query},
                timeout=settings.web_search_timeout_seconds,
            )
            soup = BeautifulSoup(response.text, "html.parser")
            formatted_results: list[str] = []

            snippets = soup.find_all(class_=lambda x: x and "snippet" in x.lower())
            if snippets:
                for node in snippets[:4]:
                    formatted_results.append(node.get_text(strip=True))
            else:
                for script in soup(["script", "style"]):
                    script.extract()
                all_text = soup.get_text(separator=" | ", strip=True)
                chunks = [chunk.strip() for chunk in all_text.split(" | ")]
                formatted_results = [
                    chunk
                    for chunk in chunks
                    if len(chunk) > 40 and "DuckDuckGo" not in chunk and "Settings" not in chunk
                ][:4]

            if not formatted_results:
                return "No web search results found."

            context = "\n\n---\n\n".join(truncate_text(result, 1200) for result in formatted_results)
            if hasattr(span, "update"):
                span.update(output={"results": len(formatted_results)})
            return context
        except Exception as exc:
            if hasattr(span, "update"):
                span.update(output={"error": str(exc)})
            return f"Web search failed: {str(exc)}"
