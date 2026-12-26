# 🔎 Codebase Agent

**An AI agent that helps you understand any open-source codebase quickly, so you can contribute better and faster. It explains how the code works, connects issues to the code behind them, and shows which files to change, citing every file it used.**

Point it at any public GitHub repo and ask things like *"How does request routing work here?"*, *"I want to fix issue #42: what do I need to change?"* or *"Where would a new CLI option be validated?"* It explores the repo the way an experienced maintainer would. It scans the file tree, reads issues, searches inside files, and reads only the code that matters.

![Screenshot: the agent picks issue #3914 in pallets/click and explains the bug and the files to change](docs/screenshot.png)

---

## Why I built this

I wanted to contribute to open source more, and I noticed the slowest part was never writing the fix. It was **understanding the code well enough to write it**:

- **Finding where things live** in a large codebase I didn't write.
- **Tracing how a feature actually works** across files, classes and helpers.
- **Connecting an issue to the code behind it**, and knowing which files to touch before spending hours reading irrelevant code.
- **Learning the project's conventions** so my PR fits in, instead of getting sent back for changes.

That ramp-up happens on every project and almost every issue, not only the first one. So I built the tool I wished I had: an agent that does that exploration with me and **shows its sources**, so I can verify everything instead of trusting a black box.

## How it speeds up contributing

| Stage | Ask the agent | What it does |
|---|---|---|
| Understand the codebase | *"Give me a tour"* · *"How does request routing work?"* | Maps the architecture and traces a feature across files |
| Understand an issue | *"Explain issue #3914 and where the bug is"* | Opens the issue, searches the code, and reads the relevant functions |
| Understand specific code | *"What does `Option.get_error_hint` do, and who calls it?"* | Finds the definition and related code in files of any size |
| Follow conventions | *"What's the testing convention? Where would my test go?"* | Finds the test layout and existing patterns to follow |
| Plan the change | *"What exactly do I need to change?"* | Gives an ordered list of files and the change needed in each, with sources |
| Choose what to work on | *"Which open issues are small and well-defined?"* | Reads open issues and checks the code each one touches |

Then you open the cited files, verify, and write the change yourself. The agent speeds up understanding. It doesn't write your PR.

---

## Features

- **Issue-aware**: reads any open issue (or filters by label like `bug`), and connects it to the code it affects.
- **Agentic exploration**: the model decides which tools to call and in what order, in a loop, until it can answer with confidence.
- **Cited sources**: every answer lists the files it relied on, each linked to GitHub.
- **Transparent reasoning**: a "How it found this" panel shows every step, e.g. *Searched `core.py` for `def get_error_hint` → Read lines 3404–3420*.
- **Repo-wide code search**: finds everywhere a function, class or error message is used, in one step.
- **Token-efficient**: compact search results, line-range reads and capped file reads instead of loading whole files.
- **Live token usage**: per-answer and per-conversation token counts, including the prompt-cache hit rate.
- **Follow-up questions**: conversation history is kept, so you can drill deeper.
- **Gemini or Claude**: switch in the sidebar. Gemini has a free tier.
- **Bring your own key**: visitors use their own API key, which is kept only in their browser session.

## How it works

```mermaid
flowchart LR
    U[User question] --> A[Agent loop]
    A -->|tool call| T{Tools}
    T --> T1[get_repo_tree]
    T --> T2[search_files]
    T --> T3[search_in_file]
    T --> T6[search_code<br/>whole repo]
    T --> T4[get_file_content<br/>line ranges]
    T --> T5[get_open_issues]
    T1 & T2 & T3 & T4 & T5 & T6 -->|GitHub REST / raw| A
    A -->|enough context| R[Answer + Sources]
```

1. The question is sent to the LLM along with six tool definitions.
2. The model calls tools (for example, list files → search a file → read lines 3404–3420), and the results go back into the conversation.
3. The loop repeats (capped at 25 rounds) until the model answers. If it hits the cap, it is asked for a best-effort answer that notes any gaps.

## Engineering decisions

| Problem | Solution |
|---|---|
| Large files (e.g. a 4,000-line `core.py`) were truncated, so the agent couldn't see code past the cut | Added `search_in_file` and line-range reads. For a lookup in Click's `core.py`, the content sent to the model dropped from **~25,000 tokens to ~760**, and the agent can now reach the whole file. |
| Finding every use of a function meant guessing files and searching them one at a time | `search_code` downloads the repo archive once, searches it in memory, and returns only matching lines. Size limits keep a huge repo from exhausting the server. |
| Every tool round re-sends the full conversation | **Prompt caching** on the growing history, so repeated context is billed at a fraction of the normal input price. The cache hit rate is shown in the UI. |
| A failed request could corrupt the chat history | The agent works on a copy of the history, which is saved only on success. History is append-only, so cached prefixes stay valid. |
| GitHub limits unauthenticated use to 60 requests/hour | File contents come from `raw.githubusercontent.com` (no rate limit). Repo trees and files are cached. There is an optional `GITHUB_TOKEN` and clear rate-limit messages. |
| Noise in the file tree | `node_modules`, build output, lockfiles, binaries and vendored code are filtered out before the model sees them. |

## Tech stack

**Python** · **Google Gemini API** · **Anthropic Claude API** (tool use, prompt caching) · **Streamlit** · **GitHub REST API**

## Run it locally

```bash
git clone https://github.com/<your-username>/github-codebase-agent.git
cd github-codebase-agent
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Paste your Gemini or Anthropic API key in the sidebar, or copy `.env.example` to `.env` and put it there.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
app.py            Streamlit UI: chat, sources, step trace, token stats
agent.py          Claude agent loop, plus the shared tool schemas and system prompt
gemini_agent.py   Gemini agent loop
github_tools.py   GitHub API wrappers: tree, code search, ranged reads, issues
tests/            Unit tests (no network or API key needed)
.streamlit/       Theme (dark mode, fonts)
```

## Try asking

**Understanding the codebase**
- "Give me a quick tour of this codebase"
- "Where does authentication live, and how does a request reach it?"
- "What does `Option.get_error_hint` do?" (on `pallets/click`)

**Working on an issue**
- "I want to fix issue #42: what files do I need to change?"
- "What's the testing convention here? Where would my test go?"
- "Which open issues are small and well-defined?"
