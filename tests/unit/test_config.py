import pytest

from culsans_research import config as cfgmod
from culsans_research.config import ConfigError, load_config


@pytest.fixture(autouse=True)
def _isolate_user_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cfgmod, "user_config_path", lambda: tmp_path / "no_user_home" / ".env")


def test_defaults(tmp_path):
    assert load_config(project_root=tmp_path, environ={}).model == "mock/mock"


def test_precedence_arg_env_dotenv(tmp_path):
    (tmp_path / ".env").write_text("CULSANS_LLM_MODEL=openai/gpt-4o\nCULSANS_LLM_API_KEY=sk-dotenv-111111\n")
    c = load_config(project_root=tmp_path, environ={})
    assert c.model == "openai/gpt-4o" and c.api_key.get_secret_value() == "sk-dotenv-111111"
    c = load_config(project_root=tmp_path, environ={"CULSANS_LLM_MODEL": "anthropic/x", "CULSANS_LLM_API_KEY": "sk-env-2"})
    assert c.model == "anthropic/x" and c.api_key.get_secret_value() == "sk-env-2"
    c = load_config(model="ollama/llama3", api_key="sk-arg-3", project_root=tmp_path, environ={"CULSANS_LLM_API_KEY": "sk-env-2"})
    assert c.model == "ollama/llama3" and c.api_key.get_secret_value() == "sk-arg-3"


def test_api_key_env_name(tmp_path):
    c = load_config(api_key_env="MI_CLAVE", project_root=tmp_path, environ={"MI_CLAVE": "sk-mine-9"})
    assert c.api_key.get_secret_value() == "sk-mine-9"
    with pytest.raises(ConfigError, match="MI_CLAVE"):
        load_config(api_key_env="MI_CLAVE", project_root=tmp_path, environ={})


def test_key_not_in_repr(tmp_path):
    c = load_config(model="anthropic/x", api_key="sk-supersecret-1", project_root=tmp_path, environ={})
    assert "supersecret" not in repr(c) and "supersecret" not in str(c) and "supersecret" not in c.model_dump_json()


def test_missing_key_clear_error(tmp_path):
    c = load_config(model="anthropic/x", project_root=tmp_path, environ={})
    with pytest.raises(ConfigError, match="Falta la API key"):
        c.require_key()
    load_config(model="ollama/llama3", project_root=tmp_path, environ={}).require_key()


def test_passthrough_env_loads_names_only(tmp_path, monkeypatch):
    from culsans_research import config

    home = tmp_path / ".culsans"
    home.mkdir()
    (home / ".env").write_text("TAVILY_API_KEY=tvly-x\nCULSANS_CONTACT_EMAIL=a@b.org\nOTRA=1\n", encoding="utf-8")
    monkeypatch.setattr(config, "user_config_path", lambda: home / ".env")
    env = {"CULSANS_CONTACT_EMAIL": "ya@definida.org"}
    loaded = config.load_passthrough_env(project_root=tmp_path, environ=env)
    assert loaded == ["TAVILY_API_KEY"] and env["TAVILY_API_KEY"] == "tvly-x"
    assert env["CULSANS_CONTACT_EMAIL"] == "ya@definida.org" and "OTRA" not in env  # no pisa lo ya definido


def test_hf_token_and_llm_vars_are_loaded_from_env_file(tmp_path, monkeypatch):
    from culsans_research import config

    (tmp_path / ".env").write_text('HF_TOKEN="hf_x"\nCULSANS_LLM_TEMPERATURE=none\n', encoding="utf-8")
    monkeypatch.setattr(config, "user_config_path", lambda: tmp_path / "no.env")
    env: dict[str, str] = {}
    loaded = config.load_passthrough_env(project_root=tmp_path, environ=env)
    assert set(loaded) == {"HF_TOKEN", "CULSANS_LLM_TEMPERATURE"} and env["HF_TOKEN"] == "hf_x"
