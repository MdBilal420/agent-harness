# Agent Harness

A terminal coding agent that works inside `workspace/`. Each user turn runs a ReAct loop: the model can call tools, the harness executes them, and the loop continues until the model replies or hits a step budget.

The harness talks to Anthropic-compatible Messages APIs (Ollama, OpenRouter, Anthropic, or Amazon Bedrock), runs bash in a Docker sandbox, and keeps session state in the workspace.

## Features

- **LLM backends:** Ollama (default), OpenRouter, Anthropic cloud, Amazon Bedrock
- **Tools:** filesystem, git, bash, web search, RAG `recall`, `update_plan`, `remember`
- **Docker sandbox:** bash runs in a container with `workspace/` mounted at `/workspace`
- **Planning:** multi-step work is tracked in `workspace/plan.md`; mutating tools are gated until a plan exists
- **Memory:** `workspace/AGENTS.md` is loaded every session and updated with `remember` and end-of-session consolidation
- **Context management:** automatic compaction when the conversation grows, plus offloading of large tool outputs
- **Tracing:** LangSmith spans for turns, model calls, and tools

## Prerequisites

- Python 3.12
- Docker (for the bash sandbox)
- An LLM provider:
  - **Ollama** running locally, or
  - **OpenRouter**, **Anthropic**, or **Bedrock** credentials
- `TAVILY_API_KEY` for `web_search`
- `VOYAGE_API_KEY` for RAG indexing and `recall`
- Optional: LangSmith API key for tracing

## Setup

From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` for your provider. `.env.example` documents Ollama, OpenRouter, Bedrock, and Anthropic. Do not commit `.env`.

Build the sandbox image (the harness expects the tag `agent-harness:0.1`):

```bash
docker build -t agent-harness:0.1 -f harness/sandbox/Dockerfile harness/sandbox
```

Index the knowledge corpus (needed for `recall`):

```bash
python -m harness.rag_index
```

Start the agent:

```bash
python -m harness.agent
```

## Configuration

Runtime defaults live in `harness/config.py`. Environment variables live in `.env`.

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `ollama`, `openrouter`, `anthropic`, or `bedrock` |
| `ANTHROPIC_MODEL` | Model id for the active provider |
| `ANTHROPIC_BASE_URL` | Ollama Anthropic-compatible endpoint |
| `OPENROUTER_API_KEY` | OpenRouter key |
| `ANTHROPIC_API_KEY` | Anthropic cloud key, or `ollama` for local Ollama |
| `AWS_REGION` / AWS credentials | Bedrock via IAM (preferred) |
| `TAVILY_API_KEY` | Web search |
| `VOYAGE_API_KEY` | RAG embeddings |
| `LANGSMITH_TRACING` | Enable LangSmith tracing |
| `LANGSMITH_API_KEY` | LangSmith key |

If `LLM_PROVIDER` is unset, the harness picks OpenRouter when `OPENROUTER_API_KEY` is set, Bedrock when AWS credentials are set, and Ollama otherwise.

For Bedrock, use an inference-profile model id (`global.` / `apac.` / `us.`), not a bare `anthropic.*` id. Prefer IAM credentials over Bedrock API keys.

## Usage

At the `you >` prompt:

- Type a task. The agent works in `workspace/`.
- Type `/compact` to force context compaction.
- Type `quit` or `exit` to leave. The harness consolidates the session into `workspace/AGENTS.md` and stops the sandbox.

`workspace/` is created on startup and is gitignored. The agent initializes a git repo there if one does not already exist.

Useful files in the workspace:

- `AGENTS.md` — durable project memory across sessions
- `plan.md` — current multi-step plan
- `.tool_outputs/` — full text of large tool results that were truncated in context

## Tools

| Tool | What it does |
| --- | --- |
| `read_file`, `write_file`, `list_files`, `create_directory`, `delete_file` | Workspace filesystem, paths confined to `workspace/` |
| `git_status`, `git_diff`, `git_log`, `git_commit`, `git_checkout`, `git_branch` | Version control in the workspace |
| `bash` | Shell commands in the Docker sandbox |
| `web_search` | Tavily search |
| `recall` | Semantic search over `knowledge/` |
| `update_plan` | Create or update tasks in `plan.md` |
| `remember` | Append an entry to `AGENTS.md` |

`write_file` cannot edit `AGENTS.md` or `plan.md`. Use `remember` and `update_plan` for those files.

Until `plan.md` exists, these tools are refused: `write_file`, `delete_file`, `create_directory`, `bash`, `git_commit`, `git_checkout`, `git_branch`.

## Project layout

```
harness/                 Agent loop, LLM client, tools, sandbox, RAG, memory
  agent.py               Interactive session and ReAct loop
  config.py              Paths, budgets, sandbox, RAG, planning
  llm.py                 Provider selection and Anthropic-compatible clients
  planning.py            plan.md support
  rag_index.py           Build the Chroma index from knowledge/
  sandbox/               Docker image and container lifecycle
  tools/                 Filesystem, git, bash, web search
  context/               Compaction and tool-output offloading
  memory/                AGENTS.md load, remember, consolidation
  prompts/               System, compaction, and session-end prompts
knowledge/               RAG corpus (sample project docs)
workspace/               Files the agent reads and writes (created at runtime)
.env.example             Provider and API key template
requirements.txt
```

## Safety notes

Bash runs inside Docker, and the harness also filters commands with the allow and deny lists in `harness/config.py`. Filesystem tools cannot leave `workspace/`. Treat the sandbox as isolation for agent commands, and keep secrets out of the workspace.
