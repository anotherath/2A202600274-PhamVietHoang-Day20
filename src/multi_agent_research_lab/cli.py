"""Command-line entrypoint for the lab."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.services.llm_client import LLMClient

app = typer.Typer(help="Multi-Agent Research Lab CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _single_agent_runner(query: str) -> ResearchState:
    """Baseline single-agent runner using one LLM call."""
    request = ResearchQuery(query=query)
    state = ResearchState(request=request)
    llm = LLMClient()
    system_prompt = (
        "You are a helpful research assistant. Answer the user's query directly "
        "with a concise, well-structured response."
    )
    response = llm.complete(system_prompt, query)
    state.final_answer = response.content
    state.agent_results.append(
        AgentResult(
            agent="baseline_single",
            content=response.content,
            metadata={
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": response.cost_usd,
            },
        )
    )
    return state


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run a minimal single-agent baseline."""
    _init()
    state, metrics = run_benchmark("baseline", query, _single_agent_runner)
    console.print(Panel.fit(state.final_answer or "", title="Single-Agent Baseline"))
    console.print(f"Latency: {metrics.latency_seconds:.2f}s")


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow."""
    _init()
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow()
    result = workflow.run(state)
    console.print(Panel.fit(result.final_answer or "", title="Multi-Agent Result"))
    console.print(f"Iterations: {result.iteration}")
    console.print(f"Route history: {result.route_history}")


@app.command("benchmark")
def benchmark(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    output: Annotated[str, typer.Option("--output", "-o", help="Report output path")] = "reports/benchmark_report.md",
) -> None:
    """Run baseline vs multi-agent and generate a benchmark report."""
    _init()
    console.print("Running baseline...")
    _, baseline_metrics = run_benchmark("baseline", query, _single_agent_runner)
    console.print("Running multi-agent...")
    _, multi_metrics = run_benchmark("multi-agent", query, lambda q: MultiAgentWorkflow().run(ResearchState(request=ResearchQuery(query=q))))

    report = render_markdown_report([baseline_metrics, multi_metrics])
    with open(output, "w", encoding="utf-8") as f:
        f.write(report)
    console.print(Panel.fit(report, title="Benchmark Report"))
    console.print(f"Report saved to {output}")


if __name__ == "__main__":
    app()
