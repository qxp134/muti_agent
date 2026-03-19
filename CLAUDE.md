# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Production-grade Multi-Agent RAG (Retrieval-Augmented Generation) System built with LangGraph for state machine orchestration. Designed as an interview portfolio project demonstrating deep understanding of Agent architecture patterns.

**Stack:** Python 3.11+ / FastAPI (backend), React 18 + TypeScript + Vite (frontend), LangGraph + LangChain (agents), ChromaDB (vector DB), Zhipu AI or OpenAI-compatible APIs (LLM)

## Development Commands

### Backend
```bash
# Setup
conda create -n multi_agent python=3.11 -y
conda activate multi_agent
pip install -r requirements.txt

# Run dev server
python -m uvicorn backend.main:app --reload --port 8000

# Run tests
pytest backend/tests -v
pytest backend/tests --cov=backend --cov-report=html  # with coverage

# Lint and format
ruff check backend/
ruff format backend/
mypy backend/
```

### Frontend
```bash
cd frontend
npm install
npm run dev      # development server
npm run build    # production build
npm run lint     # lint
```

### Initialize Knowledge Base
```bash
python scripts/seed_knowledge.py --data data/sample_knowledge.json
```

## Architecture

### Agent Workflow (StateGraph)

```
User Input -> Query Rewriter -> Router -> Parallel Tools (Vector/Web/KG) -> Synthesizer -> Quality Checker -> Human Approval -> Final Output
                  ^                                                                                                               |
                  |_______________________________________________(Self-Reflection Loop)_______________________________________________|
```

### Key Directories

- `backend/agents/` - LangGraph StateGraph implementation
  - `state.py` - AgentState TypedDict with Annotated reducers (`add_messages`, `operator.add`)
  - `graph.py` - StateGraph creation, compilation, execution
  - `nodes/` - Individual agent node implementations (query_rewriter, router, vector_retriever, web_searcher, kg_query, synthesizer, quality_checker, human_approval)
  - `tools/` - Tool implementations (vector_store, web_search, knowledge_graph)
- `backend/llm/` - LLM provider abstraction layer with factory pattern (`get_llm_provider()`)
- `backend/api/` - FastAPI routes (REST, WebSocket, SSE endpoints)
- `backend/core/` - Utilities: logging (structlog), tracing (trace ID), retry mechanisms
- `frontend/src/` - React components with React Flow visualization

### Key Design Patterns

1. **StateGraph (LangGraph)**: State machine with conditional edges, parallel execution, self-reflection loops, and `interrupt_before` for Human-in-the-Loop
2. **Provider Abstraction**: LLM provider layer switches between Zhipu AI and OpenAI via `LLM_PROVIDER` env var
3. **State Management**: `AgentState` uses Annotated reducers for message history and parallel result merging
4. **Observability**: UUID7 trace IDs, NodeExecution records with timing, structured logging

### Configuration

Environment variables (see `.env.example`):
- `ZHIPU_API_KEY` / `OPENAI_API_KEY` - LLM provider keys
- `LLM_PROVIDER` - "zhipu" or "openai"
- `CHROMA_PERSIST_DIR` - Vector database path
- `EMBEDDING_MODEL` - Default: BAAI/bge-small-zh-v1.5
- `MAX_ITERATIONS` - Self-reflection loop limit (default: 3)
- `QUALITY_THRESHOLD` - Quality score threshold (default: 0.7)
- `HITL_ENABLED` - Human-in-the-Loop toggle

## Code Notes

- Code comments are primarily in Chinese (interview-focused for Chinese market)
- All Python files contain extensive comments explaining design decisions and interview talking points
- Full type hints with mypy strict mode
- pytest-asyncio for async tests

- Fixed `useMemo` → `useEffect` bug in `FlowVisualization.tsx`
- Added request timeout with AbortController
- Fixed TypeScript type errors (NodeJS.Timeout, CustomNodeData, etc.)
- Fixed sensitive information leakage in API error responses
- Fixed hardcoded embedding model configuration

## Known Issues (未修复)

以下问题建议在后续迭代中处理：

- 所有节点的裸异常捕获 - 巻加更具体的异常类型
- 同步模型加载阻塞事件循环
- 使用延迟加载或异步初始化
- httpx 连接池优化
- Rate Limiting for external API calls
- 巻加健康检查和断路器模式

- 实现缓存层减少重复查询

- 添加 ARIA 标签提高可访问性
- 使用 `memo` 优化组件重渲染
