# 🔎 Codebase Agent

**Ask questions about any public GitHub repository in plain English and get answers that cite the exact files they came from.**

An AI agent explores the repo the way a developer would. It scans the file tree, searches inside files, reads only the parts it needs and checks open issues. It answers questions like *"Where does authentication live?"* or *"I want to fix issue #42: what files do I change?"*

![Screenshot](docs/screenshot.png)

---

## Features

- **Agentic exploration**: the model decides which tools to call and in what order, in a loop, until it can answer with confidence.
- **Cited sources**: every answer lists the files it relied on, each linked to GitHub.
- **Transparent reasoning**: a "How it found this" panel shows every step, e.g. *Searched `core.py` for `def get_error_hint` → Read lines 3404–3420*.
- **Token-efficient on large files**: Ctrl+F-style search plus line-range reads instead of loading whole files.
- **Live token usage**: per-answer and per-conversation token counts, including the prompt-cache hit rate.
- **Follow-up questions**: conversation history is kept, so you can drill deeper.
- **Bring your own key**: visitors use their own API key, which is kept only in their browser session.

## How it works

```mermaid
flowchart LR
    U[User question] --> A[Agent loop]
    A -->|tool call| T{Tools}
    T --> T1[get_repo_tree]
    T --> T2[search_files]
    T --> T3[search_in_file]
    T --> T4[get_file_content<br/>line ranges]
    T --> T5[get_open_issues]
    T1 & T2 & T3 & T4 & T5 -->|GitHub REST / raw| A
    A -->|enough context| R[Answer + Sources]
```

1. The question is sent to the LLM along with five tool definitions.
2. The model calls tools (for example, list files → search a file → read lines 3404–3420), and the results go back into the conversation.
3. The loop repeats (capped at 25 rounds) until the model answers. If it hits the cap, it is asked for a best-effort answer that notes any gaps.

## Engineering decisions

| Problem | Solution |
|---|---|
| Large files (e.g. a 4,000-line `core.py`) were truncated, so the agent couldn't see code past the cut | Added `search_in_file` and line-range reads. For a lookup in Click's `core.py`, the content sent to the model dropped from **~25,000 tokens to ~760**, and the agent can now reach the whole file. |
| Every tool round re-sends the full conversation | **Prompt caching** on the growing history, so repeated context is billed at a fraction of the normal input price. The cache hit rate is shown in the UI. |
| A failed request could corrupt the chat history | The agent works on a copy of the history, which is saved only on success. History is append-only, so cached prefixes stay valid. |
| GitHub limits unauthenticated use to 60 requests/hour | File contents come from `raw.githubusercontent.com` (no rate limit). Repo trees and files are cached. There is an optional `GITHUB_TOKEN` and clear rate-limit messages. |
| Noise in the file tree | `node_modules`, build output, lockfiles, binaries and vendored code are filtered out before the model sees them. |

## Tech stack

**Python** · **Anthropic Claude API** (tool use, prompt caching) · **Streamlit** · **GitHub REST API**

## Run it locally

```bash
git clone https://github.com/<your-username>/github-codebase-agent.git
cd github-codebase-agent
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Paste your Anthropic API key in the sidebar, or copy `.env.example` to `.env` and put it there.

## Project structure

```
app.py            Streamlit UI: chat, sources, step trace, token stats
agent.py          Agent loop, tool schemas, system prompt, token accounting
github_tools.py   GitHub API wrappers: tree, file search, ranged reads, issues
.streamlit/       Theme (dark mode, fonts)
```

## Try asking

- "Give me a quick tour of this codebase"
- "What's the testing convention here?"
- "Find me a good first issue and tell me what files I'd touch"
- "What does `Option.get_error_hint` do?" (on `pallets/click`)
