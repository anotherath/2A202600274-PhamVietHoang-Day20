"""Benchmark implementation for single-agent vs multi-agent."""

from time import perf_counter
from typing import Callable

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState

Runner = Callable[[str], ResearchState]


def run_benchmark(run_name: str, query: str, runner: Runner) -> tuple[ResearchState, BenchmarkMetrics]:
    """Measure latency, cost, and quality for a runner."""
    started = perf_counter()
    state = runner(query)
    latency = perf_counter() - started

    # Aggregate token cost across all agent results
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    for ar in state.agent_results:
        meta = ar.metadata or {}
        if meta.get("cost_usd") is not None:
            total_cost += meta["cost_usd"]
        if meta.get("input_tokens") is not None:
            total_input_tokens += meta["input_tokens"]
        if meta.get("output_tokens") is not None:
            total_output_tokens += meta["output_tokens"]

    # Simple heuristic quality score based on output length and source count
    quality = _estimate_quality(state)

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=total_cost if total_cost > 0 else None,
        quality_score=quality,
        notes=f"agents={len(state.agent_results)}, sources={len(state.sources)}, tokens={total_input_tokens + total_output_tokens}",
    )
    return state, metrics


def _estimate_quality(state: ResearchState) -> float:
    """Heuristic quality score 0-10 based on content richness."""
    score = 5.0
    if state.sources:
        score += min(len(state.sources) * 0.5, 2.0)
    if state.research_notes:
        score += 0.5
    if state.analysis_notes:
        score += 0.5
    if state.final_answer:
        length = len(state.final_answer.split())
        score += min(length / 200, 2.0)
    return min(round(score, 1), 10.0)
