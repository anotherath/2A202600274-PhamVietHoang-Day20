"""Researcher agent implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(self, llm: LLMClient | None = None, search: SearchClient | None = None) -> None:
        self.llm = llm or LLMClient()
        self.search = search or SearchClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""
        query = state.request.query
        max_sources = state.request.max_sources

        # 1. Search
        sources = self.search.search(query, max_results=max_sources)
        state.sources = sources

        # 2. Summarize sources into research notes
        source_text = "\n\n".join(
            f"[{i+1}] {s.title}\n{s.snippet}" for i, s in enumerate(sources)
        )
        system_prompt = (
            "You are a research assistant. Synthesize the provided sources into concise, "
            "structured research notes. Include key facts, dates, and names."
        )
        user_prompt = f"Query: {query}\n\nSources:\n{source_text}\n\nWrite research notes."
        response = self.llm.complete(system_prompt, user_prompt)
        state.research_notes = response.content

        state.agent_results.append(
            AgentResult(
                agent=self.name,
                content=state.research_notes or "",
                metadata={
                    "sources_count": len(sources),
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        return state
