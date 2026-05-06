"""Search client abstraction for ResearcherAgent."""

from multi_agent_research_lab.core.schemas import SourceDocument


class SearchClient:
    """Provider-agnostic search client with Tavily support and mock fallback."""

    def __init__(self, api_key: str | None = None) -> None:
        from multi_agent_research_lab.core.config import get_settings
        self.api_key = api_key or get_settings().tavily_api_key

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""
        if self.api_key:
            return self._search_tavily(query, max_results)
        return self._search_mock(query, max_results)

    def _search_tavily(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        try:
            import requests
            resp = requests.post(
                "https://api.tavily.com/search",
                headers={"Content-Type": "application/json"},
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for r in data.get("results", []):
                results.append(
                    SourceDocument(
                        title=r.get("title", "Untitled"),
                        url=r.get("url"),
                        snippet=r.get("content", ""),
                        metadata={"score": r.get("score")},
                    )
                )
            return results
        except Exception:
            return self._search_mock(query, max_results)

    def _search_mock(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Return plausible mock sources for demo and testing."""
        return [
            SourceDocument(
                title=f"Mock result {i+1} for '{query[:40]}'",
                url=f"https://example.com/result-{i+1}",
                snippet=f"This is a mock search snippet covering aspect {i+1} of the query.",
                metadata={"mock": True},
            )
            for i in range(min(max_results, 3))
        ]
