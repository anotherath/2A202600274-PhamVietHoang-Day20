"""LangGraph workflow implementation."""

from typing import Any

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span


def _supervisor_node(state: ResearchState) -> ResearchState:
    return SupervisorAgent().run(state)


def _researcher_node(state: ResearchState) -> ResearchState:
    return ResearcherAgent().run(state)


def _analyst_node(state: ResearchState) -> ResearchState:
    return AnalystAgent().run(state)


def _writer_node(state: ResearchState) -> ResearchState:
    return WriterAgent().run(state)


def _critic_node(state: ResearchState) -> ResearchState:
    return CriticAgent().run(state)


def _router_edge(state: ResearchState) -> str:
    """Return the next node name based on supervisor's last route decision."""
    if not state.route_history:
        return "researcher"
    last = state.route_history[-1]
    if last == "done":
        return "__end__"
    return last


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph."""

    def build(self) -> Any:
        """Create a LangGraph graph."""
        from langgraph.graph import StateGraph, END

        # LangGraph expects dict-like state; we use ResearchState as a dict wrapper
        # by converting to/from dict at boundaries.
        builder = StateGraph(dict)

        builder.add_node("supervisor", self._node_wrapper(_supervisor_node))
        builder.add_node("researcher", self._node_wrapper(_researcher_node))
        builder.add_node("analyst", self._node_wrapper(_analyst_node))
        builder.add_node("writer", self._node_wrapper(_writer_node))
        builder.add_node("critic", self._node_wrapper(_critic_node))

        builder.set_entry_point("supervisor")

        builder.add_conditional_edges(
            "supervisor",
            self._edge_wrapper(_router_edge),
            {
                "researcher": "researcher",
                "analyst": "analyst",
                "writer": "writer",
                "critic": "critic",
                "__end__": END,
            },
        )

        # After each worker, return to supervisor
        for worker in ["researcher", "analyst", "writer", "critic"]:
            builder.add_edge(worker, "supervisor")

        return builder.compile()

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state."""
        settings = get_settings()
        graph = self.build()

        with trace_span("workflow.run", {"query": state.request.query}):
            # Convert ResearchState to dict for LangGraph
            state_dict = state.model_dump(mode="json")
            result_dict = graph.invoke(state_dict, {"recursion_limit": settings.max_iterations + 5})
            # Convert back to ResearchState
            return ResearchState.model_validate(result_dict)

    @staticmethod
    def _node_wrapper(agent_fn: Any) -> Any:
        def wrapped(state_dict: dict) -> dict:
            rs = ResearchState.model_validate(state_dict)
            with trace_span(f"agent.{agent_fn.__name__.replace('_node', '')}"):
                updated = agent_fn(rs)
            return updated.model_dump(mode="json")
        return wrapped

    @staticmethod
    def _edge_wrapper(edge_fn: Any) -> Any:
        def wrapped(state_dict: dict) -> str:
            rs = ResearchState.model_validate(state_dict)
            return edge_fn(rs)
        return wrapped
