"""Thin wrappers around the GitHub REST API for public repositories.

No token is required. If GITHUB_TOKEN is set, it is used to raise the rate
limit from 60 to 5,000 requests/hour. File contents are fetched from
raw.githubusercontent.com, which does not count against the REST API limit.
"""

from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from pathlib import PurePosixPath

import requests

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
TIMEOUT = 20
MAX_FILE_CHARS = 100_000  # files bigger than this are cut, and the agent is told so

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "vendors", "third_party", "bower_components",
    "dist", "build", "out", "target", ".next", ".nuxt", "__pycache__", ".venv",
    "venv", "env", ".tox", ".mypy_cache", ".pytest_cache", ".idea", ".vscode",
    "coverage", ".gradle", "Pods", ".yarn",
}

BINARY_EXTS = {
    # images / media
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".icns", ".webp", ".tiff",
    ".psd", ".mp3", ".mp4", ".wav", ".ogg", ".flac", ".avi", ".mov", ".mkv", ".webm",
    # fonts
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    # archives / binaries
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".jar", ".war",
    ".exe", ".dll", ".so", ".dylib", ".a", ".o", ".obj", ".lib", ".bin", ".class",
    ".pyc", ".pyo", ".whl", ".egg", ".wasm", ".node",
    # documents / data blobs
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".sqlite", ".db",
    ".pkl", ".pickle", ".npy", ".npz", ".h5", ".parquet", ".onnx", ".pt", ".ckpt",
}

SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock", "go.sum"}


class GitHubError(Exception):
    """A GitHub request failed in a way worth showing to the user."""


class GitHubRateLimitError(GitHubError):
    """The unauthenticated (or token) rate limit is exhausted."""


def _headers() -> dict[str, str]:
    h = {"Accept": "application/vnd.github+json", "User-Agent": "github-codebase-agent"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _get(url: str, params: dict | None = None) -> requests.Response:
    try:
        resp = requests.get(url, headers=_headers(), params=params, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise GitHubError(f"Could not reach GitHub: {e}") from e

    if resp.status_code in (403, 429) and (
        resp.headers.get("X-RateLimit-Remaining") == "0" or "rate limit" in resp.text.lower()
    ):
        reset = resp.headers.get("X-RateLimit-Reset")
        wait = ""
        if reset and reset.isdigit():
            mins = max(0, int(reset) - int(time.time())) // 60 + 1
            wait = f" It resets in about {mins} minute(s)."
        tip = "" if os.getenv("GITHUB_TOKEN") else (
            " Add a GITHUB_TOKEN to your .env to raise the limit from 60 to 5,000 requests/hour."
        )
        raise GitHubRateLimitError(f"GitHub API rate limit exceeded.{wait}{tip}")
    if resp.status_code == 404:
        raise GitHubError(f"Not found on GitHub: {url}. Check the owner/repo name and that it's public.")
    if resp.status_code >= 400:
        raise GitHubError(f"GitHub returned {resp.status_code} for {url}: {resp.text[:200]}")
    return resp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_repo_url(url: str) -> tuple[str, str]:
    """Accepts https://github.com/owner/repo(.git)(/tree/...), github.com/owner/repo, or owner/repo."""
    url = url.strip()
    m = re.match(r"^(?:https?://)?(?:www\.)?github\.com/([^/\s]+)/([^/\s#?]+)", url)
    if not m:
        m = re.match(r"^([A-Za-z0-9-_.]+)/([A-Za-z0-9-_.]+)$", url)
    if not m:
        raise ValueError("Enter a GitHub URL like https://github.com/owner/repo")
    owner, repo = m.group(1), m.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    return owner, repo


def _should_skip(path: str) -> bool:
    p = PurePosixPath(path)
    if any(part in SKIP_DIRS for part in p.parts[:-1]):
        return True
    if p.name in SKIP_FILES or p.name.endswith(".min.js") or p.name.endswith(".min.css"):
        return True
    return p.suffix.lower() in BINARY_EXTS


@lru_cache(maxsize=64)
def get_repo_info(owner: str, repo: str) -> dict:
    data = _get(f"{API}/repos/{owner}/{repo}").json()
    return {
        "full_name": data["full_name"],
        "description": data.get("description") or "",
        "default_branch": data["default_branch"],
        "language": data.get("language"),
        "stars": data.get("stargazers_count", 0),
        "open_issues": data.get("open_issues_count", 0),
    }


@lru_cache(maxsize=64)
def _tree_paths(owner: str, repo: str) -> tuple[tuple[str, ...], bool]:
    branch = get_repo_info(owner, repo)["default_branch"]
    data = _get(f"{API}/repos/{owner}/{repo}/git/trees/{branch}", params={"recursive": "1"}).json()
    paths = tuple(
        item["path"] for item in data.get("tree", [])
        if item.get("type") == "blob" and not _should_skip(item["path"])
    )
    return paths, bool(data.get("truncated"))


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------

def get_repo_tree(owner: str, repo: str) -> str:
    """Full file tree (one path per line), with vendored/binary files removed."""
    paths, truncated = _tree_paths(owner, repo)
    info = get_repo_info(owner, repo)
    header = (
        f"Repository: {info['full_name']} (default branch: {info['default_branch']}, "
        f"primary language: {info['language']})\n"
        f"{len(paths)} files (binary files, node_modules, .git, vendor and build dirs excluded)"
    )
    if truncated:
        header += "\nNOTE: GitHub truncated this tree because the repo is very large; use search_files to find more."
    return header + "\n\n" + "\n".join(paths)


@lru_cache(maxsize=128)
def _file_text(owner: str, repo: str, path: str) -> str | None:
    """Downloads a file once per session. Returns None for binary files."""
    branch = get_repo_info(owner, repo)["default_branch"]
    resp = _get(f"{RAW}/{owner}/{repo}/{branch}/{path}")
    if b"\x00" in resp.content[:8000]:
        return None
    return resp.content.decode("utf-8", errors="replace")


def _load_lines(owner: str, repo: str, path: str) -> tuple[str, list[str] | None, str | None]:
    """Returns (clean_path, lines, skip_message)."""
    path = path.strip().lstrip("/")
    if _should_skip(path):
        return path, None, f"Skipped {path}: binary, vendored, or generated file."
    text = _file_text(owner, repo, path)
    if text is None:
        return path, None, f"Skipped {path}: looks like a binary file."
    return path, text.splitlines(), None


def get_file_content(
    owner: str, repo: str, path: str, start_line: int | None = None, end_line: int | None = None
) -> str:
    """Text of one file. With start_line/end_line, returns only that range (1-based, inclusive), numbered."""
    path, lines, skip = _load_lines(owner, repo, path)
    if skip:
        return skip
    total = len(lines)

    # Range read: numbered lines so the agent can keep track of where it is.
    if start_line is not None or end_line is not None:
        start = max(1, int(start_line or 1))
        end = min(total, int(end_line or total))
        if start > total:
            return f"{path} has only {total} lines; start_line {start} is past the end."
        out, size = [], 0
        for n in range(start, end + 1):
            row = f"{n}: {lines[n - 1]}"
            if size + len(row) > MAX_FILE_CHARS:
                end = n - 1
                break
            out.append(row)
            size += len(row) + 1
        note = f"[{path}: lines {start}-{end} of {total}]"
        if end < total:
            note += f" [more below: call again with start_line={end + 1}]"
        return note + "\n" + "\n".join(out)

    # Whole-file read, cut at a line boundary if too big.
    out, size = [], 0
    for line in lines:
        if size + len(line) > MAX_FILE_CHARS:
            break
        out.append(line)
        size += len(line) + 1
    text = "\n".join(out)
    if len(out) < total:
        text += (
            f"\n\n[... file truncated: showing lines 1-{len(out)} of {total}. "
            f"Use search_in_file to find what you need, or call get_file_content again "
            f"with start_line={len(out) + 1} to keep reading ...]"
        )
    return text


def search_in_file(owner: str, repo: str, path: str, query: str, context: int = 3) -> str:
    """Case-insensitive text search inside one file (like Ctrl+F). Returns matching lines with line numbers and context."""
    path, lines, skip = _load_lines(owner, repo, path)
    if skip:
        return skip
    q = query.strip().lower()
    if not q:
        return "Provide a non-empty query."
    context = max(0, min(int(context), 10))
    hits = [i for i, line in enumerate(lines) if q in line.lower()]
    if not hits:
        return f"No lines in {path} contain '{query}'."

    max_hits = 30
    shown = hits[:max_hits]
    # Merge overlapping context windows into blocks.
    blocks: list[list[int]] = []
    for i in shown:
        lo, hi = max(0, i - context), min(len(lines) - 1, i + context)
        if blocks and lo <= blocks[-1][1] + 1:
            blocks[-1][1] = max(blocks[-1][1], hi)
        else:
            blocks.append([lo, hi])

    hit_set = set(shown)
    parts = [f"{len(hits)} matching lines for '{query}' in {path} ({len(lines)} lines total):"]
    for lo, hi in blocks:
        parts.append("\n".join(
            f"{'>' if i in hit_set else ' '} {i + 1}: {lines[i]}" for i in range(lo, hi + 1)
        ))
    if len(hits) > max_hits:
        parts.append(f"... and {len(hits) - max_hits} more matches; use a more specific query.")
    return "\n---\n".join(parts)


def search_files(owner: str, repo: str, keyword: str) -> str:
    """Case-insensitive match of keyword(s) against file paths. Space-separated words must all match."""
    paths, _ = _tree_paths(owner, repo)
    words = [w.lower() for w in keyword.split() if w]
    if not words:
        return "Provide a non-empty keyword."
    hits = [p for p in paths if all(w in p.lower() for w in words)]
    if not hits:
        return f"No file paths contain '{keyword}'."
    shown = hits[:200]
    more = f"\n... and {len(hits) - 200} more" if len(hits) > 200 else ""
    return f"{len(hits)} matching paths:\n" + "\n".join(shown) + more


def get_open_issues(owner: str, repo: str, number: int | None = None, label: str | None = None) -> str:
    """Lists open issues (title, number, labels, short body). With `number`, returns that one issue in full."""
    if number is not None:
        it = _get(f"{API}/repos/{owner}/{repo}/issues/{int(number)}").json()
        if "pull_request" in it:
            return f"#{number} is a pull request, not an issue."
        labels = ", ".join(lb["name"] for lb in it.get("labels", []))
        return (
            f"#{it['number']} [{it['state']}] {it['title']}\nLabels: {labels or 'none'}\n"
            f"Comments: {it.get('comments', 0)}\nURL: {it['html_url']}\n\n{(it.get('body') or '(no description)')[:8000]}"
        )

    params = {"state": "open", "per_page": 50, "sort": "updated"}
    if label:
        params["labels"] = label
    items = [i for i in _get(f"{API}/repos/{owner}/{repo}/issues", params=params).json() if "pull_request" not in i]
    if not items:
        return "No open issues found" + (f" with label '{label}'." if label else ".")
    lines = []
    for it in items:
        labels = ", ".join(lb["name"] for lb in it.get("labels", []))
        body = " ".join((it.get("body") or "").split())[:200]
        lines.append(f"#{it['number']}: {it['title']}  [labels: {labels or 'none'}; comments: {it.get('comments', 0)}]\n    {body}")
    return f"{len(items)} open issues (most recently updated first):\n" + "\n".join(lines)
