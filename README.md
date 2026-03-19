# Multi-Agent RAG System

> 基于 LangGraph 的生产级 Multi-Agent RAG（检索增强生成）系统

## 项目简介

这是一个生产级的 Multi-Agent RAG 系统，使用 LangGraph 进行状态机编排。项目专为面试展示设计，体现对 Agent 架构模式的深入理解。

## 技术栈

- **编排框架**: LangGraph (StateGraph, Checkpointer, Interrupt)
- **后端**: FastAPI (异步接口，结构化日志)
- **前端**: React + Vite + Tailwind + React Flow
- **向量数据库**: ChromaDB
- **LLM**: 智谱 AI (GLM-4) 或 OpenAI 兼容接口

## 快速开始

### 环境准备

```bash
# 创建 conda 环境
conda create -n multi_agent python=3.11 -y
conda activate multi_agent

# 安装依赖
pip install -r requirements.txt
```

### 配置

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入 API Key
# ZHIPU_API_KEY=your_api_key_here
```

### 运行

```bash
# 启动后端
python -m uvicorn backend.main:app --reload --port 8000

# 启动前端 (新终端)
cd frontend
npm install
npm run dev
```

### 访问

- 前端: http://localhost:5173
- API 文档: http://localhost:8000/docs

## 架构

```
用户输入
    ↓
Query Rewriter (优化查询)
    ↓
Router (意图分类)
    ↓
Parallel Tools (并行检索)
├── Vector Retriever
├── Web Searcher
└── KG Query
    ↓
Synthesizer (答案综合)
    ↓
Quality Checker (Self-Reflection)
    ↓
Human Approval (人工审批)
    ↓
最终输出
```

## 面试亮点

1. **LangGraph StateGraph**: 完整的状态机实现，支持循环和回退
2. **并行执行**: 条件边返回列表自动并行
3. **Self-Reflection**: 质量检查 + 迭代优化
4. **Human-in-the-Loop**: interrupt_before 机制
5. **可观测性**: Trace ID 全链路追踪
6. **React Flow 可视化**: 前端实时展示 Agent 工作流

## 目录结构

```
backend/
├── agents/          # LangGraph 实现
│   ├── state.py     # 状态定义
│   ├── graph.py     # 图编排
│   └── nodes/       # 节点实现
├── llm/             # LLM Provider 抽象
├── api/             # FastAPI 路由
└── core/            # 工具函数
frontend/
└── src/
    ├── components/  # React 组件
    ├── hooks/       # 自定义 Hooks
    └── types/       # TypeScript 类型
```

## 测试

```bash
pytest backend/tests -v
```

## 代码质量

```bash
ruff check backend/
ruff format backend/
mypy backend/
```

## License

MIT
