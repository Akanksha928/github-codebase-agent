from pathlib import Path

import dotenv
import pytest
from streamlit.testing.v1 import AppTest

import github_tools as gh

APP = str(Path(__file__).parent.parent / "app.py")
INFO = {"full_name": "o/r", "description": "", "default_branch": "main",
        "language": "Python", "stars": 1, "open_issues": 0}


@pytest.fixture
def start(monkeypatch):
    def run(local_env):
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
        monkeypatch.setattr(dotenv, "dotenv_values", lambda *a, **k: local_env)
        monkeypatch.setattr(gh, "get_repo_info", lambda *a: INFO)
        return AppTest.from_file(APP, default_timeout=60).run()
    return run


@pytest.mark.parametrize("provider", ["Gemini", "Claude"])
def test_owner_keys_in_hosting_secrets_are_ignored(start, monkeypatch, provider):
    monkeypatch.setenv("GEMINI_API_KEY", "owner-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "owner-key")
    app = start({})
    app.selectbox[0].select(provider).run()
    assert f"🔑 Your {provider} API key" in [box.label for box in app.text_input]

    app.button(key="pop_pallets/click").click().run()
    app.chat_input[0].set_value("hi").run()
    assert not app.exception
    assert f"A {provider} API key is needed" in app.error[0].value  # stopped before any API call


def test_local_env_file_key_is_used(start):
    app = start({"ANTHROPIC_API_KEY": "local-key"})
    assert app.selectbox[0].value == "Claude"
    assert not any("API key" in box.label for box in app.text_input)
