# Deep Research Agent

一个基于 LangGraph 的深度研究助手，能够自动进行网络搜索、信息收集、内容分析，并生成结构化的研究报告。支持完全本地化部署，无需云端 API。

## ✨ 特性

- 🤖 **智能任务规划**：基于 LLM 自动拆解研究主题，生成互补的研究任务
- 🔍 **多搜索引擎支持**：DuckDuckGo（免费）、Tavily、Perplexity、SearXNG
- 🌐 **完全本地化**：支持 Ollama、LMStudio 等本地大模型，保护数据隐私
- ⚡ **流式实时响应**：SSE 实时推送研究进度，即时反馈
- 🔄 **并行任务执行**：多个研究任务并行处理，提高效率
- 📝 **笔记系统**：持久化任务进度和研究笔记，支持协作
- 📊 **结构化报告**：自动生成 Markdown 格式的专业研究报告

## 🏗️ 架构

```
┌─────────────────────────────────────────────────────────┐
│                      前端 (Vue 3)                        │
│  ┌──────────────────────────────────────────────────┐   │
│  │  研究主题输入 │ 任务面板 │ 来源展示 │ 最终报告    │   │
│  └──────────────────────────────────────────────────┘   │
│                          ↕ SSE 流式响应                  │
├─────────────────────────────────────────────────────────┤
│                  后端 (FastAPI + LangGraph)               │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │              LangGraph 工作流                      │   │
│  │                                                    │   │
│  │  START → plan → execute_task (并行) → report → END│   │
│  │                                                    │   │
│  │  • plan:      LLM 规划研究任务列表                 │   │
│  │  • execute:   搜索 → 收集来源 → 摘要               │   │
│  │  • report:    汇总结果，生成 Markdown 报告         │   │
│  └──────────────────────────────────────────────────┘   │
│                          ↕                               │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ Planning │ │ Search   │ │ Summarize│ │ Report   │   │
│  │ Service  │ │ Service  │ │ Service  │ │ Service  │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
├─────────────────────────────────────────────────────────┤
│                    外部服务层                             │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ Ollama   │ │ LMStudio │ │ OpenAI   │ │ 搜索引擎  │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
└─────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- Node.js 18+（前端开发）
- Ollama 或其他 LLM 服务（可选，用于本地模型）

### 后端安装

1. **克隆项目**

```bash
git clone https://github.com/your-username/helloagents-deepresearch.git
cd helloagents-deepresearch
```

2. **安装后端依赖**

```bash
cd backend
pip install -e .
```

或使用 uv（推荐）：

```bash
uv sync
```

3. **配置环境变量**

```bash
cp .env.example .env
```

编辑 `.env` 文件，配置你的 LLM 和搜索引擎：

```env
# 使用 OpenAI 兼容 API
LLM_PROVIDER=custom
LLM_MODEL_ID=gpt-4
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.openai.com/v1

# 或使用本地 Ollama
# LLM_PROVIDER=ollama
# LOCAL_LLM=llama3.2
# OLLAMA_BASE_URL=http://localhost:11434

# 搜索引擎（默认 DuckDuckGo，免费）
SEARCH_API=duckduckgo
```

4. **启动后端服务**

```bash
cd src
python main.py
```

服务将在 `http://localhost:8000` 启动，API 文档访问 `http://localhost:8000/docs`

### 前端安装（可选）

1. **安装依赖**

```bash
cd frontend
npm install
```

2. **启动开发服务器**

```bash
npm run dev
```

前端将在 `http://localhost:5173` 启动

## 📖 使用指南

### API 使用

#### 1. 同步研究

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "2025年大语言模型的关键技术突破"
  }'
```

#### 2. 流式研究（推荐）

```bash
curl -X POST http://localhost:8000/research/stream \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "2025年大语言模型的关键技术突破"
  }'
```

流式响应会实时推送以下事件：

- `status`: 状态消息
- `todo_list`: 任务规划列表
- `task_status`: 任务状态变更
- `sources`: 搜索来源信息
- `tool_call`: 工具调用记录
- `final_report`: 最终报告
- `done`: 研究完成

### 前端使用

1. 访问 `http://localhost:5173`
2. 输入研究主题
3. 选择搜索引擎（可选）
4. 点击"开始研究"
5. 实时查看研究进度和最终报告

## ⚙️ 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `LLM_PROVIDER` | LLM 提供商 (ollama/lmstudio/custom) | `ollama` |
| `LLM_MODEL_ID` | 模型标识 | `llama3.2` |
| `LLM_API_KEY` | API 密钥 | - |
| `LLM_BASE_URL` | API 基础 URL | - |
| `OLLAMA_BASE_URL` | Ollama 服务地址 | `http://localhost:11434` |
| `LMSTUDIO_BASE_URL` | LMStudio 服务地址 | `http://localhost:1234/v1` |
| `SEARCH_API` | 搜索引擎 (duckduckgo/tavily/searxng) | `duckduckgo` |
| `MAX_WEB_RESEARCH_LOOPS` | 最大研究循环次数 | `3` |
| `FETCH_FULL_PAGE` | 是否获取完整页面内容 | `true` |
| `ENABLE_NOTES` | 是否启用笔记功能 | `true` |
| `NOTES_WORKSPACE` | 笔记存储目录 | `./notes` |

### 搜索引擎配置

- **DuckDuckGo**：免费，无需 API Key
- **Tavily**：需要 `TAVILY_API_KEY`，在 [tavily.com](https://tavily.com) 获取
- **SearXNG**：需要自建实例，默认 `http://localhost:8888`

## 📁 项目结构

```
helloagents-deepresearch/
├── backend/
│   ├── src/
│   │   ├── main.py           # FastAPI 应用入口
│   │   ├── agent.py          # LangGraph 工作流定义
│   │   ├── config.py         # 配置管理
│   │   ├── models.py         # 数据模型
│   │   ├── prompts.py        # LLM 提示词模板
│   │   ├── utils.py          # 工具函数
│   │   └── services/
│   │       ├── planner.py    # 任务规划服务
│   │       ├── search.py     # 搜索服务
│   │       ├── summarizer.py # 摘要服务
│   │       ├── reporter.py   # 报告生成服务
│   │       ├── notes.py      # 笔记管理
│   │       └── tool_events.py# 工具调用事件追踪
│   ├── pyproject.toml        # Python 项目配置
│   └── .env.example          # 环境变量示例
│
└── frontend/
    ├── src/
    │   ├── App.vue           # 主组件
    │   ├── main.ts           # Vue 应用入口
    │   └── services/
    │       └── api.ts        # API 客户端
    ├── package.json
    └── vite.config.ts
```

## 🔧 开发

### 后端开发

```bash
cd backend

# 安装开发依赖
pip install -e ".[dev]"

# 运行 lint
ruff check src/

# 运行类型检查
mypy src/
```

### 前端开发

```bash
cd frontend

# 类型检查
npm run build

# 构建生产版本
npm run build
```

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - LLM 抽象层
- [LangGraph](https://github.com/langchain-ai/langgraph) - 智能体工作流框架
- [FastAPI](https://github.com/tiangolo/fastapi) - Web 框架
- [Vue 3](https://vuejs.org/) - 前端框架

## 📝 作者

Lance Martin
