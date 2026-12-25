# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the agent-switch authors. See LICENSE.

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_switch import providers
from agent_switch.agents import freehand
from agent_switch.providers.types import Target
from agent_switch.start import start_app
from tests.cli_support import BASE, KEY, MODEL, _launch_command
from tests.providers.conftest import fake_server_pair  # noqa: F401


@pytest.fixture(autouse = True)
def _freehand_on_path(monkeypatch):
    monkeypatch.delenv("FREEHAND_HOME", raising = False)
    monkeypatch.setattr(freehand, "_require_agent_for_launch", lambda *args: None)


def test_freehand_local_mounts_tools_in_private_profile(fake_vllm, tmp_path, monkeypatch):
    user_home = tmp_path / "personal-freehand"
    user_home.mkdir()
    user_config = user_home / "config.json"
    original_config = '{"model":"personal"}'
    user_config.write_text(original_config)
    monkeypatch.setenv("FREEHAND_HOME", str(user_home))
    skill = tmp_path / "helper"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: helper\ndescription: Test skill\n---\n")
    launched = []

    def launch(base, entry, env, command, **kwargs):
        profile = Path(env["FREEHAND_HOME"])
        config = json.loads((profile / "config.json").read_text())
        assert config["api_base"] == f"{BASE}/v1"
        assert config["provider"] == "openai-chat"
        assert config["model"] == MODEL["id"]
        assert config["context_window"] == MODEL["context_length"]
        assert config["compaction"] == {"keep_recent_tokens": 26214}
        assert env[config["api_key_env"]] == KEY
        assert config["mcp_servers"]["test"] == {
            "command": "tool", "args": ["two words"], "env": {"MODE": "local"}, "_literal": True,
        }
        assert (profile / "skills/helper/SKILL.md").read_text() == (skill / "SKILL.md").read_text()
        assert command == ["freehand", "-p", "two words"]
        launched.append(profile)

    monkeypatch.setattr(freehand, "_run", launch)
    result = CliRunner().invoke(start_app, [
        "freehand", "--url", BASE, "--mcp-stdio", "test:tool 'two words'",
        "--mcp-env", "test:MODE=local", "--skill", str(skill), "--", "-p", "two words",
    ])
    assert result.exit_code == 0, result.output
    assert not launched[0].exists()
    assert user_config.read_text() == original_config


@pytest.mark.parametrize("profile_flag", ["--persist", "--no-launch"])
def test_freehand_merges_only_project_trust_and_keeps_profile_settings(fake_vllm, tmp_path, monkeypatch, profile_flag):
    user_home = tmp_path / "personal"
    user_home.mkdir()
    user_config = user_home / "config.json"
    original = {
        "projects": {"/personal": "trusted", "/shared": "untrusted", "/bad": {"api_key": "private"}},
        "theme": "personal-theme", "api_key": "personal-key", "auth": "chatgpt",
    }
    user_config.write_text(json.dumps(original))
    monkeypatch.setenv("FREEHAND_HOME", str(user_home))
    runner = CliRunner()
    args = ["freehand", "--url", BASE, profile_flag]
    if profile_flag == "--persist":
        monkeypatch.setattr(freehand, "_run", lambda *args, **kwargs: None)
    result = runner.invoke(start_app, [*args, "--mcp-stdio", "test:tool", "--temperature", "0.2"])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    settings = json.loads(config_path.read_text())
    assert settings["projects"] == {"/personal": "trusted", "/shared": "untrusted"}
    assert settings["auth"] == "api_key"
    assert "theme" not in settings and "api_key" not in settings
    assert settings["mcp_servers"] and settings["request_extra"]
    settings.update({"theme": "dark", "gateway": {"api_base": "http://other.invalid"},
                     "projects": {"/shared": "trusted", "/local": "untrusted"},
                     "model_options": {"earlier": {"context_window": 42}}})
    config_path.write_text(json.dumps(settings))

    result = runner.invoke(start_app, [*args, "--compact-keep", "0"])
    assert result.exit_code == 0, result.output
    settings = json.loads(config_path.read_text())
    assert settings["projects"] == {"/personal": "trusted", "/shared": "trusted", "/local": "untrusted"}
    assert settings["theme"] == "dark"
    assert not {"model_options", "request_extra", "compaction", "mcp_servers", "gateway"}.intersection(settings)
    assert json.loads(user_config.read_text()) == original


@pytest.mark.parametrize("profile_flag", ["--persist", "--no-launch"])
def test_freehand_reuses_exported_home(fake_vllm, monkeypatch, tmp_path, profile_flag):
    runner = CliRunner()
    args = ["freehand", "--url", BASE]
    result = runner.invoke(start_app, [*args, "--no-launch"])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    monkeypatch.setenv("FREEHAND_HOME", str(config_path.parent))
    monkeypatch.setattr(freehand, "_run", lambda *args, **kwargs: None)
    result = runner.invoke(start_app, [*args, profile_flag, "--temperature", "0.2"])
    assert result.exit_code == 0, result.output
    assert json.loads(config_path.read_text())["request_extra"] == {"temperature": 0.2}


def test_freehand_ignores_invalid_personal_config(fake_vllm, monkeypatch, tmp_path):
    user_config = tmp_path / "config.json"
    user_config.write_bytes(b"\xff")
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    result = CliRunner().invoke(start_app, ["freehand", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    assert "projects" not in json.loads(config_path.read_text())


def test_freehand_copies_skills_for_windows_launches_through_wsl(fake_vllm, monkeypatch, tmp_path):
    skill = tmp_path / "helper"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: helper\ndescription: Test skill\n---\n")
    monkeypatch.setattr(freehand, "_wsl_windows_executable", lambda command: "freehand.exe")
    result = CliRunner().invoke(start_app, ["freehand", "--url", BASE, "--no-launch", "--skill", str(skill)])
    assert result.exit_code == 0, result.output
    injected, = (tmp_path / "agents").glob("freehand-*/skills/helper")
    assert not injected.is_symlink()
    assert (injected / "SKILL.md").read_text() == (skill / "SKILL.md").read_text()


def test_freehand_custom_headers_use_session_proxy(fake_vllm, monkeypatch):
    def start_proxy(routes, primary):
        assert primary[0].headers == {"X-Workspace": "local"}
        assert routes[MODEL["id"]][2] == KEY
        return "http://127.0.0.1:9999", "proxy-key"

    def launch(base, entry, env, command, **kwargs):
        config = json.loads((Path(env["FREEHAND_HOME"]) / "config.json").read_text())
        assert config["api_base"] == "http://127.0.0.1:9999/v1"
        assert env[config["api_key_env"]] == "proxy-key"

    monkeypatch.setattr(freehand, "start_proxy", start_proxy)
    monkeypatch.setattr(freehand, "_run", launch)
    result = CliRunner().invoke(start_app, ["freehand", "--url", BASE, "--header", "X-Workspace=local"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(("flags", "message"), [
    (["--url", BASE, "--header", "X-Local=value", "--no-launch"], "cannot be combined with --no-launch"),
    (["--url", BASE, "--header", "X-Local=value", "--persist"], "without --header"),
    (["--url", f"a:{BASE}", "--url", "b:http://localhost:8000", "--persist"], "direct connection to one server"),
    (["--url", BASE, "--", "--api-base", "http://localhost:8000"], "--api-base"),
    (["--url", BASE, "--", "--api-b=http://localhost:8000"], "--api-base"),
    (["--url", BASE, "--persist", "--", "-c", "--effort", "none"], "--reasoning off"),
    (["--url", BASE, "--persist", "--", "--resume", "id", "--effort=none"], "--reasoning off"),
    (["--mcp-stdio", "test:tool"], "needs --url or --provider for session MCP servers and skills"),
    (["--skill", "/not-read"], "needs --url or --provider for session MCP servers and skills"),
])
def test_freehand_refuses_unsupported_launch_combinations(fake_vllm, flags, message):
    result = CliRunner().invoke(start_app, ["freehand", *flags])
    assert result.exit_code != 0
    assert message in result.output


def test_freehand_help_describes_persist(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    result = CliRunner().invoke(start_app, ["freehand", "--help"])
    assert result.exit_code == 0
    assert "Use --persist with one direct server to retain sessions." in result.output
    assert "agent resumes" not in result.output


def test_freehand_persist_does_not_rewrite_resumed_compaction(fake_vllm, monkeypatch):
    launched = []

    def launch(base, entry, env, command, **kwargs):
        profile = Path(env["FREEHAND_HOME"])
        config = json.loads((profile / "config.json").read_text())
        existing = profile / "sessions" / "previous" / "config.json"
        if not launched:
            existing.parent.mkdir(parents = True)
            existing.write_text(json.dumps({"compaction": config["compaction"]}))
        else:
            assert profile == launched[0]
            assert command == ["freehand", "--continue"]
            assert "compaction" not in config
            assert json.loads(existing.read_text())["compaction"] == {"keep_recent_tokens": 39321}
        launched.append(profile)

    monkeypatch.setattr(freehand, "_run", launch)
    runner = CliRunner()
    args = ["freehand", "--url", BASE, "--persist", "--compact-keep"]
    assert runner.invoke(start_app, [*args, "0.3"]).exit_code == 0
    result = runner.invoke(start_app, [*args, "0", "--", "--continue"])
    assert result.exit_code == 0, result.output
    assert len(launched) == 2 and launched[0].exists()


def test_freehand_compact_keep_zero_clears_earlier_setting(fake_vllm, tmp_path):
    runner = CliRunner()
    args = ["freehand", "--url", BASE, "--no-launch", "--compact-keep"]
    result = runner.invoke(start_app, [*args, "0.3"])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    assert json.loads(config_path.read_text())["compaction"] == {"keep_recent_tokens": 39321}

    result = runner.invoke(start_app, [*args, "0"])
    assert result.exit_code == 0, result.output
    assert "compaction" not in json.loads(config_path.read_text())


def test_freehand_compact_keep_needs_a_known_window(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setitem(MODEL, "context_length", None)
    runner = CliRunner()
    args = ["freehand", "--url", BASE, "--no-launch", "--compact-keep", "0.3", "--compact-at", "0.85"]
    result = runner.invoke(start_app, args)
    assert result.exit_code == 0, result.output
    assert f"did not report a context length for {MODEL['id']}" in result.stderr
    assert "--compact-keep is ignored" in result.stderr
    assert "--compact-at needs a known window" in result.stderr
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    assert "compaction" not in json.loads(config_path.read_text())

    result = runner.invoke(start_app, [*args, "--context-length", "65536"])
    assert result.exit_code == 0, result.output
    assert "--compact-keep is ignored" not in result.stderr
    assert json.loads(config_path.read_text())["compaction"] == {
        "keep_recent_tokens": 19660, "enabled": True, "threshold_tokens": 55705, "reserve_tokens": 9831,
    }


@pytest.mark.parametrize("value", ["-0.1", "0.41"])
def test_freehand_compact_keep_rejects_out_of_range_values(value):
    result = CliRunner().invoke(start_app, ["freehand", "--url", BASE, "--compact-keep", value])
    assert result.exit_code != 0
    assert "Invalid value for '--compact-keep'" in result.output


def test_freehand_compact_keep_requires_a_server():
    result = CliRunner().invoke(start_app, ["freehand", "--compact-keep", "0.3"])
    assert result.exit_code != 0
    assert "--compact-keep needs --url or --provider" in result.output


def test_freehand_writes_tuning_for_the_connected_model(fake_vllm, tmp_path):
    result = CliRunner().invoke(start_app, [
        "freehand", "--url", BASE, "--no-launch", "--compact-at", "0.85",
        "--reasoning", "on", "--reasoning-effort", "medium", "--temperature", "0.4",
        "--top-p", "0.9", "--top-k", "40", "--min-p", "0.05", "--repetition-penalty", "1.1",
        "--presence-penalty", "0.3", "--max-tokens", "12000", "--", "--effort", "low",
    ])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    config = json.loads(config_path.read_text())
    assert config["reasoning_effort"] == "medium"
    assert config["max_output_tokens"] == 12000
    assert _launch_command(result.output) == ["freehand", "--effort", "low"]
    assert config["compaction"] == {
        "keep_recent_tokens": 26214, "enabled": True, "threshold_tokens": 111411, "reserve_tokens": 19661,
    }
    assert config["request_extra"] == {
        "chat_template_kwargs": {"enable_thinking": True},
        "temperature": 0.4, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
        "repetition_penalty": 1.1, "presence_penalty": 0.3,
    }


def test_freehand_resumed_effort_is_not_overridden_by_saved_request_fields(fake_vllm, monkeypatch):
    launches = []

    def launch(base, entry, env, command, **kwargs):
        config = json.loads((Path(env["FREEHAND_HOME"]) / "config.json").read_text())
        launches.append((config, command))

    monkeypatch.setattr(freehand, "_run", launch)
    runner = CliRunner()
    args = ["freehand", "--url", BASE, "--persist"]
    assert runner.invoke(start_app, [*args, "--reasoning-effort", "medium"]).exit_code == 0
    result = runner.invoke(start_app, [*args, "--", "-c", "--effort", "low"])
    assert result.exit_code == 0, result.output
    (initial, _), (current, command) = launches
    assert initial["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in initial.get("request_extra", {})
    assert "reasoning_effort" not in current
    assert command == ["freehand", "-c", "--effort", "low"]


@pytest.mark.parametrize("flags", [
    ["--reasoning", "off", "--reasoning-effort", "high"],
    ["--reasoning", "on", "--reasoning-effort", "none"],
])
def test_freehand_off_overrides_automatic_qwen_effort(fake_vllm, tmp_path, monkeypatch, flags):
    monkeypatch.setitem(MODEL, "id", "qwen3-local")
    runner = CliRunner()
    args = ["freehand", "--url", BASE, "--no-launch"]
    result = runner.invoke(start_app, [*args, *flags, "--", "--effort=low"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["freehand"]
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    config = json.loads(config_path.read_text())
    assert config["reasoning_effort"] == "none"
    assert config["request_extra"] == {"reasoning_effort": None, "chat_template_kwargs": {"enable_thinking": False}}
    result = runner.invoke(start_app, args)
    assert result.exit_code == 0, result.output
    assert not {"reasoning_effort", "request_extra"}.intersection(json.loads(config_path.read_text()))


def test_freehand_single_server_uses_each_model_window(fake_vllm, tmp_path, monkeypatch):
    models = [MODEL, {"id": "org/qwen3-small", "context_length": 8192}]
    monkeypatch.setattr(providers, "get_served_models", lambda target, key: models)
    result = CliRunner().invoke(start_app, [
        "freehand", "--url", BASE, "--no-launch", "--context-length", "65536", "--reasoning-effort", "medium",
        "--compact-at", "0.85",
    ])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    config = json.loads(config_path.read_text())
    assert config["context_window"] == 65536
    assert config["compaction"]["keep_recent_tokens"] == 13107
    assert config["compaction"]["model_overrides"]["openai-chat/org/qwen3-small"] == {
        "threshold_tokens": 6963, "reserve_tokens": 1229,
    }
    assert config["model_options"] == {
        MODEL["id"]: {"context_window": 65536, "max_output_tokens": 16384, "reasoning_effort": "medium"},
        "org/qwen3-small": {"context_window": 8192, "max_output_tokens": 2048, "reasoning_effort": "medium"},
    }


@pytest.mark.parametrize("model", ["org/DeepSeek-V4-test", "glm-5.3", "MiniMax-M3.1-Flash", "kimi-k2.7"])
def test_freehand_off_overrides_model_specific_thinking(fake_vllm, tmp_path, monkeypatch, model):
    monkeypatch.setitem(MODEL, "id", model)
    result = CliRunner().invoke(start_app, ["freehand", "--url", BASE, "--no-launch", "--reasoning", "off"])
    assert result.exit_code == 0, result.output
    config_path, = (tmp_path / "agents").glob("freehand-*/config.json")
    assert json.loads(config_path.read_text())["request_extra"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": None,
        "thinking": None,
    }


def test_freehand_proxy_keeps_bare_model_names_recognizable(fake_server_pair, monkeypatch):
    first, second = fake_server_pair
    for server in fake_server_pair:
        server.route("GET", "/v1/models", body = {"data": [{"id": "qwen3-local", "max_model_len": 8192}]})

    def launch(base, model, env, command, **kwargs):
        config = json.loads((Path(env["FREEHAND_HOME"]) / "config.json").read_text())
        assert config["model"] == "b/qwen3-local"
        assert set(config["model_options"]) == {"a/qwen3-local", "b/qwen3-local"}
        for options in config["model_options"].values():
            assert options["reasoning_effort"] == "medium"
            assert "request_extra" not in options

    monkeypatch.setattr(freehand, "_run", launch)
    result = CliRunner().invoke(start_app, [
        "freehand", "--url", f"a:{first.base}", "--url", f"b:{second.base}",
        "--model", "b:qwen3-local", "--reasoning-effort", "medium",
    ])
    assert result.exit_code == 0, result.output


def test_freehand_maps_request_fields_per_model_server(fake_vllm, monkeypatch):
    fast = Target("vllm", BASE, server = "fast")
    other = Target("lmstudio", "http://127.0.0.1:1234", server = "desktop")
    home = Target("ollama", "http://127.0.0.1:11434", server = "home")
    entry = {**MODEL, "id": f"fast/{MODEL['id']}"}
    monkeypatch.setattr(
        freehand, "_resolve_target", lambda *a, **kw: (fast._replace(upstreams = (fast, other, home)), {}),
    )

    def connect(*args, proxy_models, **kwargs):
        proxy_models.extend([
            entry, {"id": "desktop/local-model", "context_length": 8192}, {"id": "home/qwen3:4b", "context_length": 8192},
        ])
        return BASE, KEY, entry

    def launch(base, model, env, command, **kwargs):
        config = json.loads((Path(env["FREEHAND_HOME"]) / "config.json").read_text())
        assert config["model_options"] == {
            entry["id"]: {"context_window": 131072, "max_output_tokens": 6000, "reasoning_effort": "none",
                          "request_extra": {"chat_template_kwargs": {"enable_thinking": False},
                                            "repetition_penalty": 1.1, "reasoning_effort": None}},
            "desktop/local-model": {"context_window": 8192, "max_output_tokens": 4096,
                                    "request_extra": {"repeat_penalty": 1.1}},
            # Ollama reads null as unset and keeps thinking on.
            "home/qwen3:4b": {"context_window": 8192, "max_output_tokens": 4096, "reasoning_effort": "none",
                              "request_extra": {"reasoning_effort": "none"}},
        }
        assert "request_extra" not in config

    monkeypatch.setattr(freehand, "_connect", connect)
    monkeypatch.setattr(freehand, "_run", launch)
    result = CliRunner().invoke(start_app, [
        "freehand", "--url", f"fast:{BASE}", "--url", f"desktop:{other.base}", "--url", f"home:{home.base}",
        "--reasoning", "off", "--repetition-penalty", "1.1", "--max-tokens", "6000",
    ])
    assert result.exit_code == 0, result.output


def test_freehand_alias_starts_with_its_native_profile(monkeypatch):
    checked = []
    monkeypatch.setattr(freehand, "_check_alias", checked.append)
    runner = CliRunner()
    result = runner.invoke(start_app, ["freehand-personal", "--no-launch", "--", "-p", "two words"])
    assert result.exit_code == 0, result.output
    assert checked == ["freehand-personal"]
    assert _launch_command(result.output) == [
        "bash", "-ic", 'freehand-personal "$@"', "agent-switch", "-p", "two words",
    ]
    assert "FREEHAND_HOME=" not in result.output

    result = runner.invoke(start_app, ["freehand-personal", "--url", BASE])
    assert result.exit_code != 0
    assert "Use `agent-switch freehand` with --url or --provider" in result.output
