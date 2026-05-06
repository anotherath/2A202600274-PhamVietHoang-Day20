# Benchmark Report: Single-Agent vs Multi-Agent

## Metrics

| Run | Latency (s) | Cost (USD) | Quality (0-10) | Notes |
|---|---:|---:|---:|---|
| baseline | 14.11 | 0.000411 | 7.0 | agents=1, sources=0, tokens=721 |
| multi-agent | 58.48 | 0.002263 | 10.0 | agents=4, sources=5, tokens=7433 |

## Analysis
- **Latency**: Multi-agent is 44.38s (slower) than baseline.
- **Quality**: Multi-agent scored 10.0 vs baseline 7.0 (diff: +3.0).
- **Trade-off**: Multi-agent uses more latency for richer research, analysis, and critique layers.

## Traces

### LangSmith Trace

Trace từ LangSmith hiển thị luồng chạy đầy đủ của multi-agent workflow:

![LangSmith Trace](langsmith_trace.png)

*Hình 1: LangSmith trace hiển thị các bước supervisor → researcher → analyst → writer → critic với tổng thờigian 85.17s*

Các agent chạy theo thứ tự:
1. `agent._supervisor` - Router quyết định chuyển tiếp
2. `agent._researcher` - Tìm kiếm và tổng hợp sources
3. `agent._analyst` - Phân tích research notes
4. `agent._writer` - Viết final answer
5. `agent._critic` - Review và đánh giá

### Langfuse Trace

Trace từ Langfuse hiển thị span với input/output:

![Langfuse Trace](langfuse_trace.png)

*Hình 2: Langfuse trace hiển thị span `test_span` với input `{"test": true}` và output `{"status": "ok"}`*

## Failure Modes & Mitigations

1. **Max iterations exceeded**: Supervisor enforces `MAX_ITERATIONS`. Mitigation: increase limit or simplify query.
2. **LLM timeout / rate limit**: `LLMClient` uses tenacity retry with backoff. Mitigation: use mock mode for testing or add API key.
3. **Hallucination in final answer**: Critic agent flags unsupported claims. Mitigation: require citation coverage before writer stage.

## Recommendations

- Add LangSmith/Langfuse tracing for production observability.
- Implement real search (Tavily/Bing) for grounded sources.
- Add human-in-the-loop approval before writer stage for high-stakes queries.
