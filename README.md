# 🔎 Codebase Agent

**An AI agent that helps you understand any open-source codebase quickly, so you can contribute better and faster. It explains how the code works, connects issues to the code behind them, and shows which files to change, citing every file it used.**

Point it at any public GitHub repo and ask things like *"How does request routing work here?"*, *"I want to fix issue #42: what do I need to change?"* or *"Where would a new CLI option be validated?"* It explores the repo the way an experienced maintainer would. It scans the file tree, reads issues, searches inside files, and reads only the code that matters.

**[▶ Try the live app](https://codebase-agent-ak.streamlit.app/)** (bring your own API key; Gemini has a free tier)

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
- **Cited sources**: every answer explains which files it relied on, with GitHub links to the files the agent opened or searched.
- **Transparent reasoning**: a "How it found this" panel shows every step, e.g. *Searched the whole repo for `get_error_hint` → Read `core.py` lines 3845–3870*.
- **Repo-wide code search**: finds everywhere a function, class or error message is used, in one step.
- **Token-efficient**: compact search results, line-range reads and capped file reads instead of loading whole files.
- **Live token usage**: per-answer and per-conversation token counts, including the prompt-cache hit rate.
- **Follow-up questions**: conversation history is kept, so you can drill deeper.
- **Gemini or Claude**: switch in the sidebar. Gemini has a free tier.
- **Bring your own key**: visitors use their own API key, which is held in server memory for their session. The app never saves it to disk.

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
    T1 & T2 & T3 & T4 & T5 & T6 -->|GitHub REST / raw / archive| A
    A -->|enough context| R[Answer + Sources]
```

1. The question is sent to the model (Gemini or Claude) along with six tool definitions.
2. The model calls tools (for example, search the whole repo → read lines 3845–3870 of the best match), and the results go back into the conversation.
3. The loop repeats (capped at 25 rounds) until the model answers. If it hits the cap, it is asked for a best-effort answer that notes any gaps.

## Engineering decisions

| Problem | Solution |
|---|---|
| Large files (e.g. a 4,000-line `core.py`) were truncated, so the agent couldn't see code past the cut | Added `search_in_file` and line-range reads. For a lookup in Click's `core.py`, the content sent to the model dropped from **~25,000 tokens to ~760**, and the agent can now reach the whole file. |
| Finding every use of a function meant guessing files and searching them one at a time | `search_code` downloads the repo archive once, searches it in memory, and returns only matching lines. Size limits keep a huge repo from exhausting the server. |
| Every tool round re-sends the full conversation, so one large result is paid for repeatedly | Tool results are **capped before they enter the history**: whole-file reads stop at 16,000 characters, and repos with over 500 files get a folder summary. With Claude, **prompt caching** also bills repeated context at a fraction of the normal input price. |
| Visitors may not have paid API credits | Added **Gemini**, which has a free tier. Both providers share the same tools, prompt and limits. |
| A `GITHUB_TOKEN` on the server could expose its owner's private repos | Private repos are rejected with the same message as repos that don't exist. |
| A failed request could corrupt the chat history | The agent works on a copy of the history, which is saved only on success. History is append-only, so cached prefixes stay valid. |
| GitHub limits unauthenticated use to 60 requests/hour | File contents come from `raw.githubusercontent.com` (no rate limit). Repo trees and files are cached for up to 15 minutes. There is an optional `GITHUB_TOKEN` and clear rate-limit messages. |
| Noise in the file tree | `node_modules`, build output, lockfiles, binaries and vendored code are filtered out before the model sees them. |

## Tech stack

**Python** · **Google Gemini API** · **Anthropic Claude API** (tool use, prompt caching) · **Streamlit** · **GitHub REST API**

## Run it locally

```bash
git clone https://github.com/Akanksha928/github-codebase-agent.git
cd github-codebase-agent
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Choose Gemini or Claude in the sidebar and paste your API key (Gemini keys: [aistudio.google.com](https://aistudio.google.com)), or copy `.env.example` to `.env` and put it there.

## Deploy it

On [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repo with `app.py` as the main file. No secrets are required, because visitors enter their own AI key. The app reads AI keys only from a local `.env` file and ignores any set as hosting secrets, so visitors can't use the owner's quota.

`GITHUB_TOKEN` is an optional secret that raises the GitHub limit from 60 to 5,000 requests/hour. Give it public read-only access.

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
- "What does `Option.get_error_hint` do, and who calls it?" (on `pallets/click`)

**Working on an issue**
- "I want to fix issue #42: what files do I need to change?"
- "What's the testing convention here? Where would my test go?"
- "Which open issues are small and well-defined?"
