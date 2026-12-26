"""Thin wrappers around the GitHub REST API for public repositories.

No token is required. If GITHUB_TOKEN is set, it is used to raise the rate
limit from 60 to 5,000 requests/hour. File contents are fetched from
raw.githubusercontent.com, which does not count against the REST API limit.
"""

from __future__ import annotations

import io
import os
import re
import tarfile
import time
import zlib
from collections import Counter
from functools import lru_cache, wraps
from pathlib import PurePosixPath

import requests

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
CODELOAD = "https://codeload.github.com"
TIMEOUT = 20
# Tool results are re-sent on every later step, so these caps are the main control on token use.
MAX_FILE_CHARS = 16_000   # whole-file reads (about 4k tokens); longer files are cut, and the agent is told so
MAX_RANGE_CHARS = 40_000  # explicit line-range reads
MAX_TREE_PATHS = 500      # repos with more files than this get a folder summary instead of a full listing
MAX_TREE_FOLDERS = 300
# search_code limits: keep one huge repo from exhausting a small server's memory.
MAX_ARCHIVE_BYTES = 30_000_000     # compressed download
MAX_UNPACKED_BYTES = 400_000_000   # everything in the archive, including files we skip
MAX_SEARCH_BYTES = 60_000_000      # text kept in memory per repo
MAX_SEARCH_FILE_BYTES = 1_000_000  # single files above this are skipped
MAX_MATCHES = 40
MAX_MATCHES_PER_FILE = 6
MAX_MATCH_CHARS = 160
CACHE_SECONDS = 15 * 60   # caches are shared by every visitor, so they must expire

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


def _ttl_cache(maxsize: int):
    """lru_cache whose entries are dropped after at most CACHE_SECONDS."""
    def decorate(fn):
        @lru_cache(maxsize=maxsize)
        def cached(_window, *args):
            return fn(*args)

        @wraps(fn)
        def wrapper(*args):
            return cached(int(time.monotonic() // CACHE_SECONDS), *args)

        return wrapper
    return decorate


def _headers() -> dict[str, str]:
    h = {"Accept": "application/vnd.github+json", "User-Agent": "github-codebase-agent"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _not_found(url: str) -> str:
    return f"Not found on GitHub: {url}. Check the owner/repo name and that it's public."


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
        raise GitHubError(_not_found(url))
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


@_ttl_cache(maxsize=64)
def get_repo_info(owner: str, repo: str) -> dict:
    url = f"{API}/repos/{owner}/{repo}"
    data = _get(url).json()
    # GITHUB_TOKEN may be able to see private repos; visitors must not. Same message as a
    # real 404, so we don't reveal that the repo exists.
    if data.get("private"):
        raise GitHubError(_not_found(url))
    return {
        "full_name": data["full_name"],
        "description": data.get("description") or "",
        "default_branch": data["default_branch"],
        "language": data.get("language"),
        "stars": data.get("stargazers_count", 0),
        "open_issues": data.get("open_issues_count", 0),
    }


@_ttl_cache(maxsize=64)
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

def _folder_summary(paths: tuple[str, ...]) -> str:
    """Root files plus file counts for folders up to two levels deep."""
    root_files = [p for p in paths if "/" not in p]
    counts: Counter[str] = Counter()
    for p in paths:
        folders = p.split("/")[:-1]
        for depth in range(1, min(len(folders), 2) + 1):
            counts["/".join(folders[:depth]) + "/"] += 1
    # Keep the biggest folders if there are too many, but list them in path order.
    shown = sorted(name for name, _ in counts.most_common(MAX_TREE_FOLDERS))
    lines = root_files[:MAX_TREE_FOLDERS] + [f"{name} ({counts[name]} files)" for name in shown]
    hidden = len(counts) - len(shown) + max(0, len(root_files) - MAX_TREE_FOLDERS)
    if hidden:
        lines.append(f"... and {hidden} more entries not shown")
    return "\n".join(lines)


def get_repo_tree(owner: str, repo: str) -> str:
    """File tree (one path per line) with vendored/binary files removed, or a folder summary for big repos."""
    paths, truncated = _tree_paths(owner, repo)
    info = get_repo_info(owner, repo)
    header = (
        f"Repository: {info['full_name']} (default branch: {info['default_branch']}, "
        f"primary language: {info['language']})\n"
        f"{len(paths)} files (binary files, node_modules, .git, vendor and build dirs excluded)"
    )
    if truncated:
        header += "\nNOTE: GitHub truncated this tree because the repo is very large, so some files are missing here and from search_files."
    if len(paths) > MAX_TREE_PATHS:
        header += (
            "\nToo many files to list, so this shows root files and folder sizes only. "
            "Use search_files with a folder or file name to get exact paths."
        )
        return header + "\n\n" + _folder_summary(paths)
    return header + "\n\n" + "\n".join(paths)


@_ttl_cache(maxsize=128)
def _file_text(owner: str, repo: str, path: str) -> str | None:
    """Downloads a file, cached for a few minutes. Returns None for binary files."""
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
            if out and size + len(row) > MAX_RANGE_CHARS:  # always return at least one line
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
        if out and size + len(line) > MAX_FILE_CHARS:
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


@_ttl_cache(maxsize=3)
def _repo_sources(owner: str, repo: str) -> tuple[dict[str, bytes], int] | None:
    """All searchable files as {path: bytes}, plus how many were too big to include.

    Downloads the repo archive once; this doesn't count against the REST API limit.
    Returns None if the repo is too large (cached, so it isn't downloaded again).
    """
    branch = get_repo_info(owner, repo)["default_branch"]
    url = f"{CODELOAD}/{owner}/{repo}/tar.gz/refs/heads/{branch}"
    archive = io.BytesIO()
    try:
        # No auth header: only public repos are supported.
        with requests.get(url, stream=True, timeout=TIMEOUT) as resp:
            if resp.status_code != 200:
                raise GitHubError(f"Could not download {owner}/{repo} to search it (HTTP {resp.status_code}).")
            for chunk in resp.iter_content(1 << 16):
                archive.write(chunk)
                if archive.tell() > MAX_ARCHIVE_BYTES:
                    return None
    except requests.RequestException as e:
        raise GitHubError(f"Could not download {owner}/{repo} to search it: {e}") from e

    archive.seek(0)
    files: dict[str, bytes] = {}
    unpacked = kept = too_big = 0
    try:
        with tarfile.open(fileobj=archive, mode="r|gz") as tar:
            for member in tar:  # read in memory only; nothing is written to disk
                unpacked += member.size
                if unpacked > MAX_UNPACKED_BYTES:
                    return None
                path = member.name.partition("/")[2]  # drop the "repo-branch/" prefix
                if not member.isfile() or not path or _should_skip(path):
                    continue
                if member.size > MAX_SEARCH_FILE_BYTES:
                    too_big += 1
                    continue
                data = tar.extractfile(member).read()
                if b"\x00" in data[:8000]:
                    continue
                kept += len(data)
                if kept > MAX_SEARCH_BYTES:
                    return None
                files[path] = data
    except (tarfile.TarError, OSError, EOFError, zlib.error) as e:
        raise GitHubError(f"Could not read the archive of {owner}/{repo}: {e}") from e
    return files, too_big


def _is_secondary(path: str) -> bool:
    """Tests, docs and examples: still listed, but after the main source."""
    first = path.lower().split("/")[0]
    name = PurePosixPath(path).name.lower()
    return (first in {"test", "tests", "doc", "docs", "example", "examples"}
            or name.startswith("test_") or name.endswith((".md", ".rst", ".txt")))


def search_code(owner: str, repo: str, query: str, path: str | None = None) -> str:
    """Case-insensitive text search across every file. Returns compact path / line / text matches."""
    q = query.strip().lower()
    if not q:
        return "Provide a non-empty query."
    sources = _repo_sources(owner, repo)
    if sources is None:
        return (f"{owner}/{repo} is too large to search as a whole. "
                "Use search_files to find likely files, then search_in_file on each.")
    files, too_big = sources
    scope = (path or "").strip().lower()

    # Fast check on raw bytes, so only files that can match are decoded.
    maybe = re.compile(re.escape(q.encode()), re.IGNORECASE) if q.isascii() else None
    found: list[tuple[str, list[tuple[int, str]]]] = []
    for name, data in files.items():
        if scope not in name.lower() or (maybe and not maybe.search(data)):
            continue
        lines = data.decode("utf-8", errors="replace").splitlines()
        hits = [(n, line) for n, line in enumerate(lines, 1) if q in line.lower()]
        if hits:
            found.append((name, hits))

    where = f" in paths containing '{path}'" if scope else ""
    note = f"\nNOTE: {too_big} very large file(s) were not searched." if too_big else ""
    if not found:
        return f"No matches for '{query}'{where}.{note}"

    found.sort(key=lambda item: (_is_secondary(item[0]), item[0]))
    total = sum(len(hits) for _, hits in found)
    out = [f"{total} matching lines for '{query}'{where} in {len(found)} files:{note}"]
    budget = MAX_MATCHES
    rest: list[str] = []
    for name, hits in found:
        shown = hits[:min(MAX_MATCHES_PER_FILE, budget)]
        if not shown:
            rest.append(f"{name} ({len(hits)})")
            continue
        budget -= len(shown)
        out.append(name)
        for n, line in shown:
            text = line.strip()
            out.append(f"  {n}: {text[:MAX_MATCH_CHARS]}{'…' if len(text) > MAX_MATCH_CHARS else ''}")
        if len(hits) > len(shown):
            out.append(f"  ... {len(hits) - len(shown)} more in this file (use search_in_file)")
    if rest:
        out.append("Also in (match count): " + ", ".join(rest[:40]))
        if len(rest) > 40:
            out.append(f"... and {len(rest) - 40} more files; narrow the query or pass path.")
    return "\n".join(out)


def get_open_issues(owner: str, repo: str, number: int | None = None, label: str | None = None) -> str:
    """Lists open issues (title, number, labels, short body). With `number`, returns that one issue in full."""
    get_repo_info(owner, repo)  # rejects private repos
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
