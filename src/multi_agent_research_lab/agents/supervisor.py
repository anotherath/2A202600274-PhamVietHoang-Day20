"""Supervisor / router implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def run(self, state: ResearchState) -> ResearchState:
        """Update `state.route_history` with the next route."""
        settings = get_settings()
        max_iter = settings.max_iterations

        # Guard: max iterations
        if state.iteration >= max_iter:
            state.record_route("done")
            state.errors.append(f"Reached max iterations ({max_iter})")
            return state

        # Determine next agent based on current state
        next_route = self._decide_next(state)
        state.record_route(next_route)
        return state

    def _decide_next(self, state: ResearchState) -> str:
        """Routing policy: researcher -> analyst -> writer -> critic -> done."""
        history = state.route_history

        # If we haven't researched yet, start with researcher
        if "researcher" not in history:
            return "researcher"

        # If research done but not analyzed, go to analyst
        if "analyst" not in history:
            return "analyst"

        # If analysis done but not written, go to writer
        if "writer" not in history:
            return "writer"

        # If writer done but not critiqued, go to critic
        if "critic" not in history:
            return "critic"

        # All stages complete
        return "done"
