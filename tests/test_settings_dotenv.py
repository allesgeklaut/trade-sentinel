"""Settings dotenv contract: declared deployment vars load, unknown dotenv
extras still raise. SENTINEL_LLM_URL is compose-interpolated into the runtime
container and never read by the app, but must stay in the shared .env — so
Settings declares it (deployment-facing, see app/config.py). The extra=forbid
guard is the typo/retired-var catcher (it caught the old searxng_*/ollama_*
vars); these tests pin both halves so nobody "fixes" the friction with
extra='ignore'."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


def _dotenv(tmp_path: Path, body: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(body, encoding="utf-8")
    return path


def test_declared_deployment_var_loads_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTINEL_LLM_URL", raising=False)
    env_file = _dotenv(tmp_path, "SENTINEL_LLM_URL=http://runtime:4000/v1\n")
    assert Settings(_env_file=env_file).sentinel_llm_url == "http://runtime:4000/v1"


def test_unknown_dotenv_extra_still_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTINEL_BOGUS_RETIRED_VAR", raising=False)
    env_file = _dotenv(
        tmp_path,
        "SENTINEL_LLM_URL=http://runtime:4000/v1\n"
        "SENTINEL_BOGUS_RETIRED_VAR=1\n",
    )
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=env_file)
    assert any(err["type"] == "extra_forbidden" for err in excinfo.value.errors())


def test_undeclared_os_env_var_is_ignored(monkeypatch):
    # Why the deployed container tolerates compose-injected env vars that the
    # app does not declare: only the dotenv file source is strict, OS env
    # extras are skipped.
    monkeypatch.setenv("SENTINEL_BOGUS_RUNTIME_ONLY_VAR", "1")
    settings = Settings(_env_file=None)
    assert settings.sentinel_llm_url == ""
