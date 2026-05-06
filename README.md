# Multi-Agent Research System

Hệ thống nghiên cứu đa tác tử (Multi-Agent Research System) sử dụng kiến trúc **Supervisor → Researcher → Analyst → Writer → Critic**, xây dựng trên LangGraph với khả năng tracing qua LangSmith và Langfuse.

> Đây là bài lab thuộc chương trình Multi-Agent Systems, triển khai đầy đủ từ skeleton thành production-grade system.

---

## 🏗️ Kiến trúc hệ thống

```
User Query
    |
    v
+-----------+     +---------------+     +----------------+
| Supervisor| --> |  Researcher   | --> |    Analyst     |
|  (Router) |     |  (Search+LLM) |     | (Extract+Flag) |
+-----------+     +---------------+     +----------------+
    |                                           |
    |     +---------------+     +-----------+   |
    +---> |    Writer     | --> |  Critic   | <-+
          | (Synthesize)  |     | (Review)  |
          +---------------+     +-----------+
                |
                v
          Final Answer
                |
                v
      Trace + Benchmark Report
```

| Agent | Vai trò |
|-------|---------|
| **Supervisor** | Điều phối luồng, quyết định agent nào chạy tiếp theo, enforce max iterations |
| **Researcher** | Tìm kiếm nguồn (Tavily API), tổng hợp research notes |
| **Analyst** | Phân tích research notes, so sánh viewpoint, flag weak evidence |
| **Writer** | Tổng hợp research + analysis thành final answer có citations |
| **Critic** | Review final answer, đánh giá confidence, phát hiện hallucination |

---

## 📋 Yêu cầu hệ thống

- Python >= 3.11
- Windows / macOS / Linux

---

## 🚀 Cài đặt

### Bước 1: Clone và tạo môi trường

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

### Bước 2: Cài đặt dependencies

```bash
pip install -e ".[dev,llm]"
```

### Bước 3: Cấu hình API Keys

Copy file mẫu:

```bash
cp .env.example .env
```

Chỉnh sửa `.env` với keys của bạn:

```bash
# BẮT BUỘC: OpenAI API Key
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini

# KHUYẾN NGHỊ: Tavily API Key (để search thật)
TAVILY_API_KEY=tvly-your-key-here

# TÙY CHỌN: LangSmith Tracing
LANGSMITH_API_KEY=ls-your-key-here
LANGSMITH_PROJECT=multi-agent-research-lab

# TÙY CHỌN: Langfuse Tracing
LANGFUSE_PUBLIC_KEY=pk-lf-your-key
LANGFUSE_SECRET_KEY=sk-lf-your-key
LANGFUSE_HOST=https://cloud.langfuse.com

# Runtime config
MAX_ITERATIONS=6
TIMEOUT_SECONDS=60
```

> **Lưu ý**: Nếu không có API key, hệ thống tự động fallback sang **mock mode** để test.

---

## ▶️ Cách chạy

### 1. Chạy Single-Agent Baseline

```bash
python -m multi_agent_research_lab.cli baseline \
  --query "Research GraphRAG state-of-the-art and write a 500-word summary"
```

### 2. Chạy Multi-Agent Workflow

```bash
python -m multi_agent_research_lab.cli multi-agent \
  --query "Research GraphRAG state-of-the-art and write a 500-word summary"
```

Output ví dụ:
```
+---------------------------- Multi-Agent Result -----------------------------+
| ### GraphRAG: State-of-the-Art Research Summary                             |
|                                                                             |
| GraphRAG (Graph Retrieval-Augmented Generation) represents a significant    |
| advancement in AI retrieval systems...                                      |
|                                                                             |
| ### References                                                              |
| 1. A Graph RAG Approach to Query-Focused Summarization. arXiv, 2024.        |
| 2. The Rise and Evolution of RAG in 2024. RAGFlow, 2024.                    |
+-----------------------------------------------------------------------------+
Iterations: 5
Route history: ['researcher', 'analyst', 'writer', 'critic', 'done']
```

### 3. Chạy Benchmark (Baseline vs Multi-Agent)

```bash
python -m multi_agent_research_lab.cli benchmark \
  --query "Research GraphRAG state-of-the-art and write a 500-word summary" \
  --output reports/benchmark_report.md
```

Kết quả benchmark sẽ được lưu vào `reports/benchmark_report.md`.

### 4. Chạy Tests

```bash
pytest tests -v
```

---

## 📊 Kết quả Benchmark (với API thật)

| Metric | Baseline | Multi-Agent | Chênh lệch |
|--------|---------|-------------|-----------|
| **Latency** | 14.11s | 58.48s | +44s (4x) |
| **Cost** | $0.0004 | $0.0023 | +5.5x |
| **Quality** | 7.0/10 | **10.0/10** | **+3.0** |
| **Sources** | 0 | 5 real sources | +5 |
| **Tokens** | 721 | 7,433 | +10x |

**Nhận xét**: Multi-agent tốn nhiều thờigian và chi phí hơn nhưng chất lượng output vượt trội nhờ có research, analysis, và critique layers.

---

## 📁 Cấu trúc project

```
.
├── src/multi_agent_research_lab/
│   ├── agents/              # 5 agents: supervisor, researcher, analyst, writer, critic
│   ├── core/                # Config, state, schemas, errors
│   ├── graph/               # LangGraph workflow
│   ├── services/            # LLM client (OpenAI), Search client (Tavily)
│   ├── evaluation/          # Benchmark + report rendering
│   ├── observability/       # Tracing (LangSmith + Langfuse)
│   └── cli.py               # CLI entrypoint
├── configs/                 # YAML configs
├── tests/                   # Unit tests
├── reports/                 # Benchmark reports
├── notebooks/               # Optional notebooks
├── .env                     # API keys (không commit)
├── pyproject.toml           # Python project config
└── README.md                # Lab instructions (gốc)
```

---

## 🔧 Các tính năng production

| Tính năng | Mô tả |
|-----------|-------|
| **Retry/Backoff** | LLMClient dùng `tenacity` retry 3 lần với exponential backoff |
| **Max Iterations** | Supervisor enforce `MAX_ITERATIONS` để tránh loop vô hạn |
| **Mock Fallback** | Tự động dùng mock khi không có API key |
| **Token/Cost Tracking** | Theo dõi input/output tokens và estimated cost |
| **Tracing** | Tích hợp LangSmith và Langfuse |
| **Pydantic Schemas** | Tất cả input/output dùng Pydantic validation |
| **Type Hints** | Full type hints cho Python 3.11+ |

---

## 🐛 Failure Modes & Cách Fix

| Lỗi | Nguyên nhân | Fix |
|-----|-------------|-----|
| **Max iterations exceeded** | Query quá phức tạp | Tăng `MAX_ITERATIONS` hoặc rút gọn query |
| **LLM timeout** | API chậm/rate limit | `LLMClient` đã có retry tự động |
| **401 Unauthorized (LangSmith)** | Key sai/format cũ | Tạo key mới tại https://smith.langchain.com |
| **Hallucination** | LLM tự bịa thông tin | Critic agent flag + yêu cầu citations |

---

## 🔗 Links hữu ích

| Service | Link |
|---------|------|
| OpenAI API Keys | https://platform.openai.com/api-keys |
| Tavily API Keys | https://app.tavily.com |
| LangSmith | https://smith.langchain.com |
| Langfuse | https://cloud.langfuse.com |

---

## 📄 License

MIT License - xem file `LICENSE`.

---

## 🙏 Tác giả

Triển khai hoàn thiện từ starter repo của VinUniversity AI Lab.
