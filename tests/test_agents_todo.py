import os
from unittest.mock import MagicMock, patch

import pytest

from multi_agent_research_lab.agents import (
    AnalystAgent,
    CriticAgent,
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState


@pytest.fixture(autouse=True)
def mock_llm_and_search():
    """Mock LLM and search to avoid real API calls in tests."""
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(
        content="Mock LLM response for testing.",
        input_tokens=10,
        output_tokens=20,
        cost_usd=0.0,
    )
    mock_search = MagicMock()
    mock_search.search.return_value = [
        MagicMock(title="Mock Source", url="https://example.com", snippet="Mock snippet.", metadata={})
    ]

    with (
        patch("multi_agent_research_lab.agents.researcher.LLMClient", return_value=mock_llm),
        patch("multi_agent_research_lab.agents.researcher.SearchClient", return_value=mock_search),
        patch("multi_agent_research_lab.agents.analyst.LLMClient", return_value=mock_llm),
        patch("multi_agent_research_lab.agents.writer.LLMClient", return_value=mock_llm),
        patch("multi_agent_research_lab.agents.critic.LLMClient", return_value=mock_llm),
    ):
        yield


def test_supervisor_routes_researcher_first() -> None:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    SupervisorAgent().run(state)
    assert state.route_history == ["researcher"]
    assert state.iteration == 1


def test_supervisor_routes_done_after_all_stages() -> None:
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    for _ in range(5):
        SupervisorAgent().run(state)
    assert "done" in state.route_history


def test_researcher_populates_notes_and_sources() -> None:
    state = ResearchState(request=ResearchQuery(query="GraphRAG state of the art"))
    ResearcherAgent().run(state)
    assert state.research_notes is not None
    assert len(state.sources) > 0


def test_analyst_populates_analysis() -> None:
    state = ResearchState(
        request=ResearchQuery(query="GraphRAG state of the art"),
        research_notes="GraphRAG combines knowledge graphs with RAG.",
    )
    AnalystAgent().run(state)
    assert state.analysis_notes is not None


def test_writer_populates_final_answer() -> None:
    state = ResearchState(
        request=ResearchQuery(query="GraphRAG state of the art"),
        research_notes="GraphRAG combines knowledge graphs with RAG.",
        analysis_notes="Key claim: improved retrieval via graph structure.",
    )
    WriterAgent().run(state)
    assert state.final_answer is not None


def test_critic_appends_critique() -> None:
    state = ResearchState(
        request=ResearchQuery(query="GraphRAG state of the art"),
        final_answer="GraphRAG is great.",
        sources=[],
    )
    CriticAgent().run(state)
    assert "[CRITIQUE]" in (state.analysis_notes or "")
