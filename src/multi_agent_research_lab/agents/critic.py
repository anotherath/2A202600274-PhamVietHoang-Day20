"""Critic agent implementation for fact-checking and safety review."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class CriticAgent(BaseAgent):
    """Optional fact-checking and safety-review agent."""

    name = "critic"

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings."""
        final = state.final_answer or ""
        sources = state.sources
        source_titles = [s.title for s in sources]

        system_prompt = (
            "You are a critical reviewer. Check the final answer for hallucinations, "
            "unsupported claims, missing citations, and tone issues. Rate confidence 1-10."
        )
        user_prompt = (
            f"Query: {state.request.query}\n\n"
            f"Final Answer:\n{final}\n\n"
            f"Sources used: {', '.join(source_titles) or 'None'}\n\n"
            "Provide critique and confidence score."
        )
        response = self.llm.complete(system_prompt, user_prompt)

        # Append critique as an extra note
        state.analysis_notes = (state.analysis_notes or "") + "\n\n[CRITIQUE]\n" + response.content

        state.agent_results.append(
            AgentResult(
                agent=self.name,
                content=response.content,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        return state
