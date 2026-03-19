# Multi-Agent RAG System 面试指南

> 本文档基于此项目整理了 10 个高频面试题及参考回答，帮助你充分展示对 Agent 架构的理解。

---

## 目录

1. [什么是 LangGraph？为什么要用它而不是 LangChain Chain？](#1-什么是-langgraph为什么要用它而不是-langchain-chain)
2. [解释 StateGraph 的工作原理](#2-解释-stategraph-的工作原理)
3. [如何实现 Agent 的并行执行？](#3-如何实现-agent-的并行执行)
4. [什么是 Human-in-the-Loop？如何实现？](#4-什么是-human-in-the-loop如何实现)
5. [Self-Reflection 模式是什么？在你的项目中如何应用？](#5-self-reflection-模式是什么在你的项目中如何应用)
6. [如何保证 Agent 系统的可观测性？](#6-如何保证-agent-系统的可观测性)
7. [解释 RAG 的工作原理及其优化策略](#7-解释-rag-的工作原理及其优化策略)
8. [如何设计 Multi-Agent 系统的架构？](#8-如何设计-multi-agent-系统的架构)
9. [生产环境中 Agent 系统有哪些挑战？如何解决？](#9-生产环境中-agent-系统有哪些挑战如何解决)
10. [请介绍你在这个项目中的技术选型理由](#10-请介绍你在这个项目中的技术选型理由)

---

## 1. 什么是 LangGraph？为什么要用它而不是 LangChain Chain？

### 参考回答

LangGraph 是 LangChain 团队开发的状态机框架，专门用于构建复杂的 Agent 工作流。相比 LangChain 的 Chain，它有以下优势：

**核心区别：**

| 特性 | LangChain Chain | LangGraph |
|------|-----------------|-----------|
| 执行模式 | 线性/固定分支 | 状态机（支持循环） |
| 条件路由 | 有限支持 | 原生支持条件边 |
| 并行执行 | 需要额外配置 | 返回列表自动并行 |
| 状态管理 | 无内置状态 | StateGraph 统一管理 |
| 断点续传 | 不支持 | Checkpointer 持久化 |
| 人工干预 | 困难 | interrupt_before 原生支持 |

**在我的项目中**，选择 LangGraph 的原因：

```python
# 1. 支持循环和回退（Self-Reflection 需要）
graph.add_conditional_edges(
    "quality_checker",
    should_iterate,  # 根据质量分数决定回退还是继续
    {
        "human_approval": "human_approval",
        "query_rewriter": "query_rewriter",  # 回退到查询重写
        "parallel_tools": "router",           # 回退重新检索
    },
)

# 2. 并行执行多个检索 Agent
def route_by_intent(state: AgentState) -> list[str]:
    return ["vector_retriever", "web_searcher", "kg_query"]  # 自动并行

# 3. Human-in-the-Loop
compiled_graph = graph.compile(
    checkpointer=SqliteSaver.from_conn_string("checkpointer.db"),
    interrupt_before=["human_approval"],  # 在审批节点前暂停
)
```

---

## 2. 解释 StateGraph 的工作原理

### 参考回答

StateGraph 是 LangGraph 的核心概念，它将工作流建模为一个**状态机**，其中：

- **State（状态）**：所有节点共享的数据结构
- **Node（节点）**：执行具体任务的函数
- **Edge（边）**：节点之间的连接，包括普通边和条件边

**State 设计的关键点：**

```python
class AgentState(TypedDict):
    # 普通 field：直接覆盖
    original_query: str

    # 带 reducer 的 field：增量更新
    # 面试点：add_messages 是 LangGraph 内置 reducer
    messages: Annotated[list[Message], add_messages]

    # operator.add reducer：列表追加（并行节点结果合并）
    # 面试点：并行执行时，多个节点返回的列表会自动合并
    vector_results: Annotated[list[RetrievalResult], operator.add]
    web_results: Annotated[list[RetrievalResult], operator.add]
```

**节点函数的设计模式：**

```python
async def query_rewriter_node(state: AgentState) -> dict[str, Any]:
    """
    输入：完整的状态
    输出：部分状态更新（LangGraph 会自动合并）
    """
    original_query = state["original_query"]
    rewritten_query = await llm.rewrite(original_query)

    # 只返回需要更新的字段
    return {
        "rewritten_query": rewritten_query,
        "node_executions": [NodeExecution(...)],
    }
```

**面试加分点：**
- 提到 TypedDict 提供类型安全和 IDE 支持
- 解释 Annotated + reducer 的合并策略
- 说明状态必须可序列化（支持 Checkpointer）

---

## 3. 如何实现 Agent 的并行执行？

### 参考回答

在 LangGraph 中，**条件边返回列表时自动并行执行**：

```python
# 条件路由函数返回节点名称列表
def route_by_intent(state: AgentState) -> list[str]:
    decision = state.get("route_decision")

    if decision == "all_sources":
        # 返回列表 = 并行执行这三个节点
        return ["vector_retriever", "web_searcher", "kg_query"]
    elif decision == "vector_web":
        return ["vector_retriever", "web_searcher"]
    else:
        return ["vector_retriever"]

# 添加条件边
graph.add_conditional_edges(
    "router",
    route_by_intent,
    {
        "vector_retriever": "vector_retriever",
        "web_searcher": "web_searcher",
        "kg_query": "kg_query",
    },
)
```

**并行结果合并的关键：**

```python
class AgentState(TypedDict):
    # 使用 operator.add reducer
    # 并行节点各自返回列表，LangGraph 自动合并
    vector_results: Annotated[list[RetrievalResult], operator.add]
    web_results: Annotated[list[RetrievalResult], operator.add]
```

**汇聚点设计：**

```python
# 所有并行节点完成后，汇聚到 synthesizer
graph.add_edge("vector_retriever", "synthesizer")
graph.add_edge("web_searcher", "synthesizer")
graph.add_edge("kg_query", "synthesizer")
```

---

## 4. 什么是 Human-in-the-Loop？如何实现？

### 参考回答

Human-in-the-Loop（人机协同）是一种设计模式，允许人类在关键决策点介入 AI 系统。这在以下场景非常重要：

- 高风险决策（金融、医疗）
- 合规性要求（内容审核）
- 质量保障（关键输出审核）

**LangGraph 实现方式：**

```python
# 1. 使用 Checkpointer 持久化状态
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string("checkpointer.db")

# 2. 配置 interrupt_before
compiled_graph = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["human_approval"],  # 在此节点前暂停
)

# 3. 执行时会在 human_approval 前暂停
result = await graph.ainvoke(
    initial_state,
    config={"configurable": {"thread_id": "session-001"}}
)

# 4. 检查是否需要审批
state = await graph.aget_state(config)
if state.values.get("requires_approval"):
    # 等待人工输入...

    # 5. 更新状态后继续执行
    await graph.aupdate_state(
        config,
        values={"approved": True, "human_feedback": "Looks good"}
    )

    # 6. 继续执行
    result = await graph.ainvoke(None, config)
```

**在我的项目中：**

```python
# 质量检查后决定是否需要人工审批
async def quality_checker_node(state: AgentState) -> dict:
    if quality_score < 0.7:
        return {"requires_approval": True, ...}
    return {"requires_approval": False, ...}
```

---

## 5. Self-Reflection 模式是什么？在你的项目中如何应用？

### 参考回答

Self-Reflection（自我反思）是 Agent 的一种能力，让模型能够**评估自己的输出质量**，并根据评估结果决定是否需要改进。

**实现架构：**

```
[生成答案] -> [质量评估] -> [分数 >= 阈值?]
                                |
                    +-----------+-----------+
                    |                       |
                  [通过]                [回退改进]
                    |                       |
              [输出结果]         [重新查询/重新生成]
```

**代码实现：**

```python
# 1. 质量评估节点
async def quality_checker_node(state: AgentState) -> dict:
    answer = state.get("synthesized_answer")
    query = state["original_query"]

    # 使用 LLM 评估答案质量
    evaluation = await llm.evaluate(
        query=query,
        answer=answer,
        criteria=["relevance", "accuracy", "completeness"]
    )

    return {
        "quality_score": evaluation.score,
        "quality_feedback": evaluation.feedback,
    }

# 2. 条件边：根据质量决定下一步
def should_iterate(state: AgentState) -> str:
    quality_score = state.get("quality_score", 0)
    iteration_count = state.get("iteration_count", 0)
    MAX_ITERATIONS = 3

    if quality_score >= 0.7:
        return "human_approval"  # 质量达标
    elif iteration_count < MAX_ITERATIONS:
        return "query_rewriter"  # 回退改进
    else:
        return "final_output"    # 强制输出（降级策略）

# 3. 添加条件边
graph.add_conditional_edges(
    "quality_checker",
    should_iterate,
    {
        "human_approval": "human_approval",
        "query_rewriter": "query_rewriter",
        "final_output": END,
    },
)
```

**面试加分点：**
- 提到防止无限循环（MAX_ITERATIONS）
- 提到降级策略（迭代超限后强制输出）
- 提到反馈机制（quality_feedback 用于改进）

---

## 6. 如何保证 Agent 系统的可观测性？

### 参考回答

可观测性是生产级 Agent 系统的关键要求。我在项目中实现了三层可观测性：

**1. Trace ID 全链路追踪**

```python
# 每个请求生成唯一 Trace ID
from uuid6 import uuid7

def generate_trace_id() -> str:
    return str(uuid7())  # 时间排序，便于索引

# 上下文传递
trace_id_var: ContextVar[str] = ContextVar("trace_id")

# 中间件自动注入
@app.middleware("http")
async def trace_middleware(request, call_next):
    trace_id = set_trace_id()
    response = await call_next(request)
    response.headers["X-Trace-ID"] = trace_id
    return response
```

**2. 节点执行记录**

```python
class NodeExecution(TypedDict):
    node_name: str
    start_time: float
    end_time: float
    duration_ms: float
    status: Literal["success", "failed", "running"]
    error_message: Optional[str]
    metadata: Optional[dict]

# 每个节点记录执行信息
async def query_rewriter_node(state: AgentState) -> dict:
    start_time = time.time()
    try:
        result = await llm.invoke(...)
        return {
            "rewritten_query": result,
            "node_executions": [NodeExecution(
                node_name="query_rewriter",
                start_time=start_time,
                end_time=time.time(),
                duration_ms=(time.time() - start_time) * 1000,
                status="success",
            )]
        }
    except Exception as e:
        return {
            "node_executions": [NodeExecution(
                status="failed",
                error_message=str(e),
            )]
        }
```

**3. 结构化日志**

```python
import structlog

logger = structlog.get_logger()

# 结构化日志，便于 ELK 等系统解析
logger.info(
    "query_completed",
    trace_id=trace_id,
    duration_ms=duration,
    iteration_count=iteration_count,
)
```

**前端可视化：**
- React Flow 展示工作流状态
- 节点执行详情面板
- 实时状态更新（WebSocket）

---

## 7. 解释 RAG 的工作原理及其优化策略

### 参考回答

**RAG 基本原理：**

```
用户查询 -> [Query Rewriter] -> [Retriever] -> [Context + Query] -> [LLM] -> 答案
```

**优化策略（项目中实现的）：**

| 策略 | 描述 | 代码位置 |
|------|------|---------|
| 查询重写 | 优化用户查询，增加上下文 | `query_rewriter_node` |
| 多源检索 | 向量 + Web + 知识图谱并行 | `route_by_intent` |
| 重排序 | 按相关性分数排序 | `get_all_retrieval_results` |
| 答案综合 | 多源信息融合 | `synthesizer_node` |
| 质量检查 | Self-Reflection | `quality_checker_node` |

**向量检索优化：**

```python
# 1. 选择合适的 Embedding 模型
# 中文场景推荐 BGE 系列
embedding_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 2. 设置合理的 top_k 和阈值
results = vector_store.search(query, n_results=5)
filtered = [r for r in results if r.score >= 0.3]  # 阈值过滤

# 3. 元数据过滤（提高精度）
results = vector_store.search(
    query,
    where={"category": "technical"}  # 元数据过滤
)
```

---

## 8. 如何设计 Multi-Agent 系统的架构？

### 参考回答

**架构设计原则：**

1. **单一职责**：每个 Agent 专注一个领域
2. **松耦合**：Agent 之间通过状态通信，不直接依赖
3. **可观测**：每个节点记录执行信息
4. **可恢复**：错误时有降级策略

**我的项目架构：**

```
┌─────────────────────────────────────────────────────────────┐
│                        StateGraph                           │
│  ┌─────────────┐    ┌─────────┐    ┌──────────────────┐    │
│  │   Query     │───>│ Router  │───>│ Parallel Tools   │    │
│  │   Rewriter  │    │(条件路由)│    │ ├─ Vector        │    │
│  └─────────────┘    └─────────┘    │ ├─ Web Search    │    │
│       ↑                            │ └─ KG Query      │    │
│       │                            └────────┬─────────┘    │
│       │                                     │              │
│       │                              ┌──────▼──────┐       │
│       │                              │ Synthesizer │       │
│       │                              └──────┬──────┘       │
│       │                                     │              │
│       │                              ┌──────▼──────┐       │
│       │                              │  Quality    │       │
│       └──────────────────────────────│  Checker    │       │
│                 (Self-Reflection)    └──────┬──────┘       │
│                                            │               │
│                                     ┌──────▼──────┐       │
│                                     │   Human     │       │
│                                     │  Approval   │       │
│                                     └──────┬──────┘       │
│                                            │               │
│                                     ┌──────▼──────┐       │
│                                     │   Output    │       │
│                                     └─────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

**状态设计：**

```python
class AgentState(TypedDict):
    # 输入
    original_query: str
    rewritten_query: Optional[str]

    # 路由
    route_decision: Optional[Literal["vector_only", "web_only", ...]]

    # 检索结果（并行合并）
    vector_results: Annotated[list, operator.add]
    web_results: Annotated[list, operator.add]

    # 输出
    synthesized_answer: Optional[str]
    quality_score: Optional[float]

    # 可观测性
    trace_id: str
    node_executions: Annotated[list, operator.add]
```

---

## 9. 生产环境中 Agent 系统有哪些挑战？如何解决？

### 参考回答

| 挑战 | 解决方案 | 代码示例 |
|------|---------|---------|
| **LLM 调用失败** | 重试机制 + 降级策略 | `@with_retry(max_attempts=3)` |
| **无限循环** | 最大迭代次数限制 | `MAX_ITERATIONS = 3` |
| **状态丢失** | Checkpointer 持久化 | `SqliteSaver.from_conn_string()` |
| **响应慢** | 流式输出 + 并行执行 | `astream_events()` |
| **成本高** | 缓存 + 路由优化 | 规则路由优先于 LLM 路由 |
| **可观测性差** | Trace ID + 结构化日志 | `structlog` |

**重试策略实现：**

```python
from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential_jitter

@with_retry(max_attempts=3)
async def call_llm(prompt: str) -> str:
    return await llm.invoke(prompt)
```

**降级策略：**

```python
async def query_rewriter_node(state: AgentState) -> dict:
    try:
        rewritten = await llm.rewrite(query)
    except Exception as e:
        # 降级：使用原始查询
        logger.warning("rewrite_failed", error=str(e))
        rewritten = state["original_query"]

    return {"rewritten_query": rewritten}
```

---

## 10. 请介绍你在这个项目中的技术选型理由

### 参考回答

| 组件 | 选型 | 理由 |
|------|------|------|
| **Orchestration** | LangGraph | 支持循环、条件路由、并行、人工干预 |
| **LLM Provider** | 智谱 AI + 抽象层 | 国产模型合规，抽象层便于切换 |
| **Vector DB** | ChromaDB | 轻量级、嵌入式部署、适合 Demo |
| **Backend** | FastAPI | 原生异步、自动文档、Pydantic 集成 |
| **Frontend** | React + React Flow | React Flow 可视化 Agent 流转是亮点 |
| **状态持久化** | SQLite Checkpointer | 简单可靠，生产可换 Redis |

**架构亮点：**

1. **Provider 抽象层**：便于切换模型
2. **Trace ID 全链路追踪**：问题定位
3. **React Flow 可视化**：直观展示工作流
4. **Self-Reflection**：质量保障
5. **Human-in-the-Loop**：关键决策人工审核

---

## 面试技巧

1. **结合代码讲解**：打开项目代码，边展示边讲解
2. **强调设计决策**：不仅说"怎么实现"，更要说"为什么这样设计"
3. **提及权衡**：如"为什么选择 ChromaDB 而不是 Pinecone"
4. **展示可观测性**：运行系统，展示 Trace ID 和节点执行详情
5. **讨论扩展性**：如"如果要支持 10 倍用户量，你会怎么优化"

---

## 项目运行方式

```bash
# 1. 激活环境
conda activate multi_agent

# 2. 配置 API Key
# 编辑 .env 文件，填入 ZHIPU_API_KEY

# 3. 初始化向量数据库（可选）
python scripts/seed_knowledge.py --data data/sample_knowledge.json

# 4. 启动后端
python -m uvicorn backend.main:app --reload --port 8000

# 5. 启动前端（新终端）
cd frontend && npm run dev

# 6. 访问
# 前端: http://localhost:5173
# API 文档: http://localhost:8000/docs
```

---

**祝你面试顺利！**
