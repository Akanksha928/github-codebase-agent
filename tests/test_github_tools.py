import io
import tarfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import github_tools as gh

INFO = {"full_name": "o/r", "default_branch": "main", "language": "Python"}


@pytest.fixture
def repo(monkeypatch):
    """Serve a fake repo archive. Returns a function that sets its files."""
    monkeypatch.setattr(gh, "get_repo_info", lambda o, r: INFO)
    # A fresh cache per test, so tests can't see each other's repos.
    fresh = gh._ttl_cache(maxsize=3)(gh._repo_sources.__wrapped__)
    monkeypatch.setattr(gh, "_repo_sources", fresh)

    def serve(files, status=200):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for path, data in files.items():
                data = data.encode() if isinstance(data, str) else data
                member = tarfile.TarInfo(f"r-main/{path}")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        resp = MagicMock(status_code=status)
        resp.__enter__.return_value = resp
        resp.iter_content.return_value = [buf.getvalue()]
        get = MagicMock(return_value=resp)
        monkeypatch.setattr(gh.requests, "get", get)
        return get

    return serve


@pytest.mark.parametrize("url", [
    "https://github.com/pallets/click", "github.com/pallets/click.git",
    "https://github.com/pallets/click/tree/main/src", "pallets/click",
])
def test_parse_repo_url(url):
    assert gh.parse_repo_url(url) == ("pallets", "click")


def test_parse_repo_url_rejects_other_text():
    with pytest.raises(ValueError):
        gh.parse_repo_url("not a repo")


def test_search_code_finds_every_use_with_line_numbers(repo):
    repo({"tests/test_a.py": "hint()\n", "src/a.py": "x = 1\ndef hint():\n    pass\n", "src/b.py": "HINT()\n"})
    out = gh.search_code("o", "r", "hint(")
    assert out.startswith("3 matching lines for 'hint(' in 3 files:")
    assert "src/a.py\n  2: def hint():" in out
    assert out.index("src/b.py") < out.index("tests/test_a.py")  # main source first


def test_search_code_path_filter_and_no_match(repo):
    repo({"src/a.py": "hint\n", "docs/a.md": "hint\n"})
    assert "docs/a.md" not in gh.search_code("o", "r", "hint", path="src/")
    assert gh.search_code("o", "r", "absent") == "No matches for 'absent'."


def test_search_code_treats_query_as_plain_text(repo):
    repo({"a.py": "f(x)\nfoo\n"})
    assert gh.search_code("o", "r", "f(x)").startswith("1 matching lines")
    assert gh.search_code("o", "r", ".*").startswith("No matches")


def test_search_code_skips_binary_and_vendored_files(repo):
    repo({"a.py": "hint\n", "node_modules/x.js": "hint\n", "blob.dat": b"\x00hint"})
    assert "in 1 files" in gh.search_code("o", "r", "hint")


def test_search_code_output_stays_small_and_reports_the_rest(repo):
    repo({f"f{i:03}.py": ("hint " + "x" * 500 + "\n") * 20 for i in range(60)})
    out = gh.search_code("o", "r", "hint")
    assert out.startswith("1200 matching lines for 'hint' in 60 files:")
    assert "Also in (match count):" in out
    assert len(out) < 10_000


def test_search_code_downloads_once(repo):
    get = repo({"a.py": "one two\n"})
    gh.search_code("o", "r", "one")
    gh.search_code("o", "r", "two")
    assert get.call_count == 1


@pytest.mark.parametrize("limit", ["MAX_ARCHIVE_BYTES", "MAX_UNPACKED_BYTES", "MAX_SEARCH_BYTES"])
def test_search_code_refuses_huge_repos_without_retrying(repo, monkeypatch, limit):
    get = repo({"a.py": "hint\n"})
    monkeypatch.setattr(gh, limit, 1)
    assert "too large" in gh.search_code("o", "r", "hint")
    assert "too large" in gh.search_code("o", "r", "hint")
    assert get.call_count == 1


def test_search_code_reports_oversized_files(repo, monkeypatch):
    repo({"a.py": "hint\n", "big.py": "hint\n" * 10})
    monkeypatch.setattr(gh, "MAX_SEARCH_FILE_BYTES", 20)
    assert "1 very large file(s) were not searched" in gh.search_code("o", "r", "hint")


def test_search_code_download_failure(repo):
    repo({}, status=500)
    with pytest.raises(gh.GitHubError):
        gh.search_code("o", "r", "hint")


def test_whole_file_read_is_capped_and_resumable(monkeypatch):
    lines = [f"line {n} " + "x" * 50 for n in range(1, 2001)]
    monkeypatch.setattr(gh, "_file_text", lambda *a: "\n".join(lines))
    out = gh.get_file_content("o", "r", "a.py")
    assert len(out) < gh.MAX_FILE_CHARS + 500
    resume = int(out.rsplit("start_line=", 1)[1].split()[0])
    assert f"{resume}: line {resume} " in gh.get_file_content("o", "r", "a.py", start_line=resume, end_line=resume)


def test_single_huge_line_still_makes_progress(monkeypatch):
    monkeypatch.setattr(gh, "_file_text", lambda *a: "short\n" + "x" * 50_000 + "\nend")
    assert "start_line=3" in gh.get_file_content("o", "r", "a.py", start_line=2)


def test_big_tree_becomes_folder_summary(monkeypatch):
    monkeypatch.setattr(gh, "get_repo_info", lambda o, r: INFO)
    paths = ("README.md",) + tuple(f"src/pkg/f{i}.py" for i in range(gh.MAX_TREE_PATHS))
    monkeypatch.setattr(gh, "_tree_paths", lambda o, r: (paths, False))
    out = gh.get_repo_tree("o", "r")
    assert "README.md" in out and f"src/pkg/ ({gh.MAX_TREE_PATHS} files)" in out
    assert "f1.py" not in out


def test_private_repos_look_missing(monkeypatch):
    monkeypatch.setattr(gh, "_get", lambda *a, **k: SimpleNamespace(json=lambda: {"private": True}))
    for call in (gh.get_repo_info, gh.get_repo_tree, gh.get_open_issues, lambda o, r: gh.search_code(o, r, "x")):
        with pytest.raises(gh.GitHubError, match="Not found"):
            call("private-owner", "private-repo")


def test_cache_expires(monkeypatch):
    calls = []
    cached = gh._ttl_cache(maxsize=2)(lambda x: calls.append(x))
    now = [0]
    monkeypatch.setattr(gh.time, "monotonic", lambda: now[0])
    cached(1), cached(1)
    assert len(calls) == 1
    now[0] = gh.CACHE_SECONDS
    cached(1)
    assert len(calls) == 2
