"""Benchmark report rendering."""

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render benchmark metrics to markdown with analysis."""
    lines = [
        "# Benchmark Report: Single-Agent vs Multi-Agent",
        "",
        "## Metrics",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality (0-10) | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.6f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        lines.append(f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} | {item.notes} |")

    lines.extend(["", "## Analysis"])
    baseline = next((m for m in metrics if m.run_name == "baseline"), None)
    multi = next((m for m in metrics if m.run_name == "multi-agent"), None)

    if baseline and multi:
        latency_diff = multi.latency_seconds - baseline.latency_seconds
        lines.append(
            f"- **Latency**: Multi-agent is {latency_diff:.2f}s "
            f"({'slower' if latency_diff > 0 else 'faster'}) than baseline."
        )
        if baseline.quality_score is not None and multi.quality_score is not None:
            quality_diff = multi.quality_score - baseline.quality_score
            lines.append(
                f"- **Quality**: Multi-agent scored {multi.quality_score:.1f} vs "
                f"baseline {baseline.quality_score:.1f} (diff: {quality_diff:+.1f})."
            )
        lines.append(
            "- **Trade-off**: Multi-agent uses more latency for richer research, "
            "analysis, and critique layers."
        )
    else:
        lines.append("- Incomplete data for comparison.")

    lines.extend([
        "",
        "## Failure Modes & Mitigations",
        "",
        "1. **Max iterations exceeded**: Supervisor enforces `MAX_ITERATIONS`. "
        "Mitigation: increase limit or simplify query.",
        "2. **LLM timeout / rate limit**: `LLMClient` uses tenacity retry with backoff. "
        "Mitigation: use mock mode for testing or add API key.",
        "3. **Hallucination in final answer**: Critic agent flags unsupported claims. "
        "Mitigation: require citation coverage before writer stage.",
        "",
        "## Recommendations",
        "",
        "- Add LangSmith/Langfuse tracing for production observability.",
        "- Implement real search (Tavily/Bing) for grounded sources.",
        "- Add human-in-the-loop approval before writer stage for high-stakes queries.",
    ])

    return "\n".join(lines) + "\n"
