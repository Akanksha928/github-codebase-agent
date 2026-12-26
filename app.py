"""Streamlit UI for the GitHub Codebase Intelligence Agent.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import anthropic
import httpx2
import streamlit as st
from dotenv import dotenv_values, load_dotenv
from google.genai import errors as genai_errors

import gemini_agent
import github_tools as gh
from agent import AgentResult, ToolCall, ask, new_usage

load_dotenv()

# AI keys are read only from a local .env file, never from environment variables or hosting
# secrets. .env is git-ignored, so a deployed app can't spend its owner's quota on visitors.
LOCAL_ENV = dotenv_values(Path(__file__).with_name(".env"))

st.set_page_config(page_title="Codebase Agent", page_icon="🔎", layout="wide")

EXAMPLES = [
    "Give me a quick tour of this codebase",
    "Where does authentication live?",
    "What's the testing convention here?",
    "Find me a good first issue and tell me what files I'd touch",
    "How do I add a new API endpoint?",
]

class MissingKeyError(Exception):
    """No API key configured locally or pasted by the visitor."""


# provider -> (environment variable, key placeholder, where to get a key)
PROVIDERS = {
    "Gemini": ("GEMINI_API_KEY", "Gemini API key", "aistudio.google.com"),
    "Claude": ("ANTHROPIC_API_KEY", "sk-ant-...", "console.anthropic.com"),
}

POPULAR_REPOS = [
    ("pallets/click", "CLI toolkit · Python"),
    ("pallets/flask", "Web framework · Python"),
    ("psf/requests", "HTTP library · Python"),
    ("expressjs/express", "Web framework · JS"),
]

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 1100px; }
      [data-testid="stChatMessage"] { border-radius: 12px; }
      .hero h1 { margin-bottom: 0.2rem; }
      .hero p  { opacity: 0.75; font-size: 1.05rem; margin-top: 0; }
      .step    { font-size: 0.92rem; line-height: 1.7; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# State + helpers
# ---------------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("repo", None)          # (owner, repo)
    st.session_state.setdefault("repo_info", None)
    st.session_state.setdefault("api_messages", [])    # full Claude history, append-only
    st.session_state.setdefault("chat", [])            # what the UI renders
    st.session_state.setdefault("usage_total", new_usage())
    st.session_state.setdefault("pending", None)       # question queued by a starter button


def reset_conversation() -> None:
    st.session_state.api_messages = []
    st.session_state.chat = []
    st.session_state.usage_total = new_usage()


def load_repo(url: str) -> bool:
    """Loads a repo into the session. On failure, shows the error and returns False."""
    try:
        owner, repo = gh.parse_repo_url(url)
        with st.spinner(f"Loading {owner}/{repo}…"):
            info = gh.get_repo_info(owner, repo)
        if st.session_state.repo != (owner, repo):
            reset_conversation()
        st.session_state.repo = (owner, repo)
        st.session_state.repo_info = info
        return True
    except ValueError as e:
        st.error(str(e))
    except gh.GitHubRateLimitError as e:
        st.error(f"⏳ {e}")
    except gh.GitHubError as e:
        st.error(str(e))
    return False


def total_in(u: dict[str, int]) -> int:
    return u["input"] + u["cache_write"] + u["cache_read"]


def total_tokens(u: dict[str, int]) -> int:
    return total_in(u) + u["output"]


def cache_pct(u: dict[str, int]) -> int:
    return round(100 * u["cache_read"] / total_in(u)) if total_in(u) else 0


def describe_call(c: ToolCall) -> str:
    """One human-readable line per tool call."""
    i = c.input

    def code(v) -> str:
        return f"<code>{html.escape(str(v))}</code>"

    path = code(i.get("path", ""))
    if c.name == "get_repo_tree":
        text = "🌳 Listed all files in the repo"
    elif c.name == "search_files":
        text = f"🔍 Looked for files named like {code(i.get('keyword', ''))}"
    elif c.name == "search_code":
        text = f"🔎 Searched the whole repo for {code(i.get('query', ''))}"
        if i.get("path"):
            text += f" in {path}"
    elif c.name == "search_in_file":
        text = f"🔦 Searched {path} for {code(i.get('query', ''))}"
    elif c.name == "get_file_content":
        if i.get("start_line") or i.get("end_line"):
            text = f"📄 Read {path} lines {i.get('start_line') or 1}–{i.get('end_line') or 'end'}"
        else:
            text = f"📄 Read {path}"
    elif c.name == "get_open_issues":
        if i.get("number"):
            text = f"🐛 Opened issue #{i['number']}"
        else:
            text = "🐛 Listed open issues" + (f" labelled {code(i['label'])}" if i.get("label") else "")
    else:
        text = f"🔧 {c.name}"
    detail = html.escape(f"⚠️ {c.summary}" if c.is_error else c.summary)
    return f"{text} <span style='opacity:.6'>— {detail}</span>" if detail else text


def render_details(turn: dict, owner: str, repo: str, branch: str) -> None:
    u = turn.get("usage")
    if u:
        st.caption(
            f"🪙 {total_tokens(u):,} tokens · {cache_pct(u)}% from cache · {u['output']:,} out · "
            f"{u['api_calls']} API call(s)",
            help=(f"Input: {total_in(u):,} ({u['cache_read']:,} cache reads — cheapest; "
                  f"{u['cache_write']:,} cache writes; {u['input']:,} uncached)\n\n"
                  f"Output: {u['output']:,} (the model's thinking + answer — most expensive per token)"),
        )
    files, calls = turn["files_read"], turn["tool_calls"]
    if not (files or calls):
        return
    c1, c2 = st.columns(2)
    with c1:
        if files:
            with st.expander(f"📂 Sources ({len(files)} file{'s' if len(files) != 1 else ''})"):
                for p in files:
                    st.markdown(f"- [`{p}`](https://github.com/{owner}/{repo}/blob/{branch}/{p})")
    with c2:
        if calls:
            with st.expander(f"🧭 How it found this ({len(calls)} steps)"):
                for n, c in enumerate(calls, 1):
                    st.markdown(f"<div class='step'>{n}. {describe_call(c)}</div>", unsafe_allow_html=True)


def conversation_markdown(owner: str, repo: str) -> str:
    out = [f"# {owner}/{repo} — Codebase Agent\n", f"_Exported {datetime.now():%Y-%m-%d %H:%M}_\n"]
    for t in st.session_state.chat:
        out += [f"\n## Q: {t['question']}\n", t["answer"], ""]
    return "\n".join(out)


init_state()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("📦 Repository")
    with st.form("repo_form", border=False):
        url = st.text_input("GitHub repo URL", placeholder="github.com/owner/repo  or  owner/repo",
                            label_visibility="collapsed")
        if st.form_submit_button("Load repo", type="primary", use_container_width=True) and url:
            load_repo(url)

    # The two providers store history differently, so switching starts a new conversation.
    configured = [p for p, (env, _, _) in PROVIDERS.items() if LOCAL_ENV.get(env)]
    names = list(PROVIDERS)
    provider = st.selectbox("🤖 AI provider", names, index=names.index(configured[0]) if configured else 0,
                            on_change=reset_conversation, help="Switching clears the conversation.")
    env_name, key_hint, key_site = PROVIDERS[provider]

    # Bring-your-own-key: a locally configured key (.env) is used if present; otherwise the
    # visitor pastes their own. It lives only in this browser session and is never stored.
    user_key = ""
    if not LOCAL_ENV.get(env_name):
        user_key = st.text_input(
            f"🔑 Your {provider} API key", type="password", key=f"user_api_key_{provider}",
            placeholder=key_hint,
            help=f"Used only for your session, never saved. Get one at {key_site}.",
        ).strip()
        if not user_key:
            st.caption("Paste your own API key to ask questions. Browsing repos works without one.")

    if provider == "Gemini":
        st.caption("Gemini has a free tier. Google may use free-tier questions to improve its products.")

    if st.session_state.repo:
        tot = st.session_state.usage_total
        st.divider()
        st.subheader("🪙 Token usage")
        if tot["api_calls"]:
            a, b = st.columns(2)
            a.metric("Total", f"{total_tokens(tot):,}")
            b.metric("From cache", f"{cache_pct(tot)}%",
                     help="Share of input tokens read from cache. Higher is cheaper.")
            a.metric("Output", f"{tot['output']:,}")
            b.metric("API calls", tot["api_calls"])
        else:
            st.caption("Ask a question to see token usage here.")

        st.divider()
        owner, repo = st.session_state.repo
        if st.session_state.chat:
            st.download_button("⬇️ Download chat (.md)", conversation_markdown(owner, repo),
                               file_name=f"{owner}-{repo}-chat.md", use_container_width=True)
        if st.button("🧹 Clear conversation", use_container_width=True):
            reset_conversation()
            st.rerun()

# ---------------------------------------------------------------------------
# Welcome screen (no repo loaded)
# ---------------------------------------------------------------------------
if not st.session_state.repo:
    st.markdown(
        "<div class='hero'><h1>🔎 Codebase Agent</h1>"
        "<p>Ask questions about any public GitHub repo. The agent explores the code and answers "
        "with the files it used as sources.</p></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("**Paste a repo URL in the sidebar, or try one of these:**")
    cols = st.columns(len(POPULAR_REPOS))
    for col, (name, blurb) in zip(cols, POPULAR_REPOS):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(blurb)
            if st.button("Open", key=f"pop_{name}", use_container_width=True):
                if load_repo(name):
                    st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Repo header
# ---------------------------------------------------------------------------
owner, repo = st.session_state.repo
info = st.session_state.repo_info
branch = info["default_branch"]

with st.container(border=True):
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.markdown(f"### [{info['full_name']}](https://github.com/{info['full_name']})")
        if info["description"]:
            st.caption(info["description"])
    with right:
        st.markdown(
            f":orange-badge[⭐ {info['stars']:,}] :blue-badge[{info['language'] or 'n/a'}] "
            f":gray-badge[🌿 {branch}] :green-badge[🐛 {info['open_issues']:,} open]"
        )

# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
for turn in st.session_state.chat:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        render_details(turn, owner, repo, branch)

if not st.session_state.chat:
    st.markdown("##### 💡 Not sure what to ask? Pick one:")
    choice = st.pills("Starter questions", EXAMPLES, label_visibility="collapsed", key="starter")
    if choice:
        st.session_state.pending = choice
        del st.session_state["starter"]
        st.rerun()

typed = st.chat_input(f"Ask anything about {owner}/{repo}…")
question = typed or st.session_state.pop("pending", None)
st.session_state.pending = None

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Exploring the repo…", expanded=True)
        # Work on a copy so a failed run doesn't leave a half-finished turn in the history.
        working = list(st.session_state.api_messages)
        result: AgentResult | None = None
        error: str | None = None
        try:
            api_key = (LOCAL_ENV.get(env_name) or "").strip() or user_key
            if not api_key:
                raise MissingKeyError
            if provider == "Gemini":
                run, client = gemini_agent.ask, gemini_agent.make_client(api_key)
            else:
                run, client = ask, anthropic.Anthropic(api_key=api_key)
            result = run(client, working, owner, repo, question,
                         on_tool_call=lambda c: status.markdown(describe_call(c), unsafe_allow_html=True))
        except gh.GitHubRateLimitError as e:
            error = f"⏳ {e}"
        except MissingKeyError:
            error = f"🔑 A {provider} API key is needed. Paste yours in the sidebar (it's used only for your session)."
        except anthropic.AuthenticationError:
            error = "🔑 That API key was rejected. Check it in the sidebar and try again."
        except anthropic.RateLimitError:
            error = "Anthropic API rate limit hit. Wait a moment and try again."
        except anthropic.APIStatusError as e:
            error = f"Anthropic API error ({e.status_code}): {e.message}"
        except anthropic.APIConnectionError:
            error = "Couldn't reach the Anthropic API. Check your network connection."
        except genai_errors.APIError as e:
            if e.code == 429:
                error = "Gemini rate limit or free quota reached. Wait a minute and try again; daily limits reset overnight."
            elif e.code in (401, 403) or "api key" in str(e.message).lower():
                error = "🔑 That Gemini API key was rejected. Check it and try again."
            elif e.code in (503, 504):
                error = "Gemini is overloaded right now. Try again in a minute."
            else:
                error = f"Gemini API error ({e.code}): {e.message}"
        except httpx2.HTTPError:
            error = "Couldn't reach the Gemini API. Check your network connection."
        except gh.GitHubError as e:
            error = str(e)

        if error:
            status.update(label="Something went wrong", state="error", expanded=False)
            st.error(error)
        else:
            assert result is not None
            status.update(label=f"Done — {len(result.tool_calls)} steps, {len(result.files_read)} files",
                          state="complete", expanded=False)
            st.session_state.api_messages = working
            for k, v in result.usage.items():
                st.session_state.usage_total[k] += v
            st.session_state.chat.append({
                "question": question,
                "answer": result.answer,
                "files_read": result.files_read,
                "tool_calls": result.tool_calls,
                "usage": result.usage,
            })
            st.rerun()  # redraw the chat history + sidebar totals
