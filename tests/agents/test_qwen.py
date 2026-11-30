# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the agent-switch authors. See LICENSE.

"""Qwen Code launches, model routing, and session settings."""

import json
import os
import re
import shlex
import shutil
import subprocess
import urllib.request
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agent_switch import start
from agent_switch.core import proxy
from tests.cli_support import BASE, KEY, MODEL, _assert_env_unset, _launch_command
from tests.providers.conftest import fake_server_pair  # noqa: F401
from tests.start_split import set_start_attr


def _invoke(*args):
    return CliRunner().invoke(start.start_app, ["qwen", *args])


def _setting_path(output, variable):
    pattern = rf'^\$env:{variable} = "([^"]+)"$' if os.name == "nt" else (
        rf"^export {variable}=(.+)$"
    )
    match = re.search(pattern, output, re.MULTILINE)
    assert match, output
    return Path(match[1] if os.name == "nt" else shlex.split(match[1])[0])


def test_native_qwen_keeps_native_options_and_home(monkeypatch):
    set_start_attr(monkeypatch, "_connect", lambda *a, **k: pytest.fail("must not connect"))

    result = _invoke("--no-launch", "--yolo", "--", "-y", "--approval-mode=plan", "-m", "mine")

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["qwen", "--approval-mode", "yolo", "-m", "mine"]
    assert "QWEN_HOME" not in result.output
    assert "QWEN_RUNTIME_DIR" not in result.output


def test_qwen_alias_only_routes_native(monkeypatch):
    set_start_attr(monkeypatch, "_check_alias", lambda alias: None)
    runner = CliRunner()
    result = runner.invoke(start.start_app, ["qwen-work", "--no-launch", "--", "--continue"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [
        "bash", "-ic", 'qwen-work "$@"', "agent-switch", "--continue",
    ]

    result = runner.invoke(start.start_app, ["qwen-work", "--no-launch", "--url", BASE])
    assert result.exit_code == 1
    assert "use `agent-switch qwen`" in result.output


@pytest.mark.parametrize("args", [("--as-subagent",), ("--compact-keep", "0.3")])
def test_qwen_rejects_unsupported_flags(args):
    result = _invoke("--url", BASE, "--no-launch", *args)
    assert result.exit_code == 1
    assert f"{args[0]} is not supported for qwen" in result.output


def test_qwen_single_server_recipes_keep_private_independent_routing(fake_vllm):
    args = [
        "--url", BASE, "--no-launch", "--header", "X-Session=private-header",
        "--context-length", "12000", "--max-tokens", "1024", "--temperature", "0.2",
        "--reasoning", "off", "--reasoning-effort", "high", "--compact-at", "0.8",
        "--", "--bare", "-m", "wrong", "--auth-type=anthropic", "--openai-api-key", "private-override",
        "--openai-base-url=http://elsewhere.test", "--output-format", "json", "hello",
    ]
    result = _invoke(*args)

    assert result.exit_code == 0, result.output
    for private in (KEY, "private-header", "private-override"):
        assert private not in result.output
    home = _setting_path(result.output, "QWEN_HOME")
    config_path = home / "settings.json"
    config = json.loads(config_path.read_text())
    [(provider, [model])] = config["modelProviders"].items()
    assert provider != "openai"
    assert config["providerProtocol"][provider] == "openai"
    assert model["id"] == "agent-switch/" + MODEL["id"]
    assert model["name"] == MODEL["id"]
    assert model["baseUrl"] == BASE + "/v1"
    assert model["wireApi"] == "chat-completions"
    assert config["env"][model["envKey"]] == KEY
    generation = model["generationConfig"]
    assert generation["contextWindowSize"] == 12000
    assert generation["customHeaders"]["X-Session"] == "private-header"
    assert generation["samplingParams"]["max_tokens"] == 1024
    body = generation["extra_body"]
    assert body["model"] == MODEL["id"]
    assert body["temperature"] == 0.2
    assert body["reasoning_effort"] == "high"
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    overlay = _setting_path(result.output, "QWEN_CODE_SYSTEM_SETTINGS_PATH")
    assert json.loads(overlay.read_text())["context"]["autoCompactThreshold"] == 0.8
    command = _launch_command(result.output)
    assert command[command.index("--auth-type") + 1] == "openai"
    assert command[command.index("--model") + 1] == model["id"]
    assert "--allowed-mcp-server-names=" in command
    assert command[-3:] == ["--output-format", "json", "hello"]
    assert "wrong" not in command and "--bare" not in command
    _assert_env_unset(result.output, "QWEN_CODE_SIMPLE")
    if os.name != "nt":
        assert home.stat().st_mode & 0o077 == 0
        assert config_path.stat().st_mode & 0o077 == 0

    second = _invoke("--url", BASE, "--no-launch", "--max-tokens", "256")
    assert second.exit_code == 0, second.output
    assert _setting_path(second.output, "QWEN_HOME") != home
    assert json.loads(config_path.read_text()) == config


def test_qwen_rejects_multiple_servers_in_a_recipe(fake_vllm):
    result = _invoke("--url", f"a:{BASE}", "--url", f"b:{BASE}", "--no-launch")
    assert result.exit_code == 1
    assert "--no-launch cannot be combined with more than one --url" in result.output
    assert fake_vllm == []


def test_qwen_cleans_settings_and_resumes_only_persisted_runtime(fake_vllm, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda *a, **k: "qwen")
    monkeypatch.setenv("QWEN_HOME", "user-home")
    monkeypatch.setenv("QWEN_RUNTIME_DIR", "user-runtime")
    recorded = []

    def run(command, env, **kwargs):
        home, runtime = (Path(env[name]) for name in ("QWEN_HOME", "QWEN_RUNTIME_DIR"))
        assert (home / "settings.json").is_file()
        runtime.mkdir(parents = True, exist_ok = True)
        marker = runtime / "session"
        recorded.append((home, runtime, marker.is_file(), command[-1]))
        marker.touch()
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(subprocess, "run", run)
    for args in ([], ["--persist"], ["--persist", "--", "--continue"]):
        result = _invoke("--url", BASE, *args)
        assert result.exit_code == 0, result.output

    assert len({record[0] for record in recorded}) == 3
    assert all(not record[0].exists() for record in recorded)
    assert not recorded[0][1].exists()
    assert recorded[1][1] == recorded[2][1]
    assert (recorded[2][1] / "session").is_file()
    assert recorded[2][2:] == (True, "--continue")


def test_qwen_routes_same_named_models_with_per_server_parameters(monkeypatch, fake_server_pair):
    left, right = fake_server_pair
    left.route("GET", "/v1/models", body = {"data": [{"id": "same", "max_model_len": 12000}]})
    right.route("GET", "/v1/models", body = {"data": [{"id": "same"}]})
    right.route("GET", "/api/v1/models", body = {"models": [
        {"key": "same", "loaded_instances": [{"config": {"context_length": 24000}}]},
    ]})
    for server in (left, right):
        server.route("POST", "/v1/chat/completions", body = {"ok": True})

    def run(command, env, **kwargs):
        config = json.loads((Path(env["QWEN_HOME"]) / "settings.json").read_text())
        [models] = config["modelProviders"].values()
        entries = {model["name"]: model for model in models}
        assert entries.keys() == {"a:same", "b:same"}
        assert command[command.index("--model") + 1] == entries["b:same"]["id"]
        for name, window in (("a:same", 12000), ("b:same", 24000)):
            entry = entries[name]
            generation = entry["generationConfig"]
            assert generation["contextWindowSize"] == window
            assert generation["samplingParams"]["max_tokens"] == window // 4
            data = json.dumps(generation["extra_body"]).encode()
            token = config["env"][entry["envKey"]]
            request = urllib.request.Request(
                entry["baseUrl"] + "/chat/completions", data = data,
                headers = {"Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(request, timeout = 5) as response:
                assert response.status == 200
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(shutil, "which", lambda *a, **k: "qwen")
    monkeypatch.setattr(subprocess, "run", run)
    result = _invoke(
        "--url", f"a:{left.base}", "--url", f"b:{right.base}", "--model", "b:same",
        "--api-key", "a:left-key", "--api-key", "b:right-key",
        "--header", "a:X-Route=left", "--header", "b:X-Route=right",
        "--reasoning", "off", "--repetition-penalty", "1.2",
    )

    assert result.exit_code == 0, result.output
    assert left.requests[-1][2:] == (
        {"model": "same", "chat_template_kwargs": {"enable_thinking": False}, "repetition_penalty": 1.2},
        "Bearer left-key",
    )
    assert right.requests[-1][2:] == ({"model": "same", "repeat_penalty": 1.2}, "Bearer right-key")
    assert left.header_logs[-1][2]["X-Route"] == "left"
    assert right.header_logs[-1][2]["X-Route"] == "right"


def test_qwen_catalog_matches_proxy_after_upstream_listing_changes(monkeypatch, fake_server_pair):
    first, second = fake_server_pair
    first.route("GET", "/v1/models", body = {"data": [{"id": "stable", "max_model_len": 16384}]})
    second.route("GET", "/v1/models", body = {"data": [{"id": "stable", "max_model_len": 32768}]})
    start_proxy = proxy.start_proxy

    def start_proxy_then_reload(routes, primary):
        base, token = start_proxy(routes, primary)
        second.route("GET", "/v1/models", body = {"data": [
            {"id": "stable", "max_model_len": 8192},
            {"id": "newly-loaded", "max_model_len": 4096},
        ]})
        return base, token

    catalogs = {}

    def run(command, env, **kwargs):
        settings = json.loads((Path(env["QWEN_HOME"]) / "settings.json").read_text())
        [models] = settings["modelProviders"].values()
        catalogs["qwen"] = {
            model["name"]: model["generationConfig"]["contextWindowSize"]
            for model in models
        }
        token = settings["env"][models[0]["envKey"]]
        request = urllib.request.Request(
            models[0]["baseUrl"] + "/models", headers = {"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(request, timeout = 5) as response:
            catalogs["proxy"] = {m["id"]: m["context_length"] for m in json.load(response)["data"]}
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(proxy, "start_proxy", start_proxy_then_reload)
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: "qwen")
    monkeypatch.setattr(subprocess, "run", run)
    result = _invoke("--url", f"first:{first.base}", "--url", f"second:{second.base}")

    assert result.exit_code == 0, result.output
    assert catalogs["proxy"] == {"first:stable": 16384, "second:stable": 32768}
    assert catalogs["qwen"] == catalogs["proxy"]


def test_qwen_native_adds_mcp_and_skills_without_writing_native_settings(tmp_path, monkeypatch):
    system = tmp_path / "system" / "settings.json"
    system.parent.mkdir()
    original = '{"skills": {"directories": ["/existing-skills"]}, /* keep */ "model": {"name": "mine"}}'
    system.write_text(original)
    monkeypatch.setenv("QWEN_CODE_SYSTEM_SETTINGS_PATH", str(system))
    monkeypatch.delenv("QWEN_CODE_SYSTEM_DEFAULTS_PATH", raising = False)
    source = tmp_path / "local-skill"
    source.mkdir()
    (source / "SKILL.md").write_text("---\nname: local-skill\ndescription: A skill.\n---\n")
    result = _invoke(
        "--no-launch", "--skill", f"renamed:{source}",
        "--mcp-url", "web:http://127.0.0.1:1/mcp", "--mcp-header", "web:X-Key=hidden-mcp-key",
        "--", "--mcp-config", '{"secret":"ignored-key"}', "--continue",
    )

    assert result.exit_code == 0, result.output
    assert "hidden-mcp-key" not in result.output and "ignored-key" not in result.output
    assert "QWEN_HOME" not in result.output and "QWEN_RUNTIME_DIR" not in result.output
    assert "--allowed-mcp-server-names" not in result.output
    assert _setting_path(result.output, "QWEN_CODE_SYSTEM_DEFAULTS_PATH") == (
        system.parent / "system-defaults.json"
    )
    overlay = _setting_path(result.output, "QWEN_CODE_SYSTEM_SETTINGS_PATH")
    config = json.loads(overlay.read_text())
    assert config["model"]["name"] == "mine"
    existing, injected = config["skills"]["directories"]
    assert existing == "/existing-skills"
    assert "name: renamed" in (Path(injected) / "renamed" / "SKILL.md").read_text()
    assert system.read_text() == original
    command = _launch_command(result.output)
    assert command[-1] == "--continue"
    mcp_config = Path(command[command.index("--mcp-config") + 1])
    assert json.loads(mcp_config.read_text()) == {"mcpServers": {
        "web": {"httpUrl": "http://127.0.0.1:1/mcp", "headers": {"X-Key": "hidden-mcp-key"}},
    }}
    if os.name != "nt":
        assert mcp_config.stat().st_mode & 0o077 == 0


def test_qwen_routed_mcp_allowlist_and_skill_set(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, **kwargs: "npx" if name == "npx" else None)
    source = tmp_path / "bundle" / "local-skill"
    source.mkdir(parents = True)
    (source / "SKILL.md").write_text("---\nname: local-skill\ndescription: A skill.\n---\n")
    result = _invoke(
        "--url", BASE, "--no-launch", "--skill-set", f"bundle:{source.parent}",
        "--mcp-stdio", "local:node server.js", "--mcp-env", "local:CHECK=hidden-env",
        "--mcp-oauth-url", "oauth:https://provider.test/mcp",
        "--", "--allowed-mcp-server-names", "ghost", "other", "--prompt", "hello",
    )

    assert result.exit_code == 0, result.output
    assert "hidden-env" not in result.output
    home = _setting_path(result.output, "QWEN_HOME")
    assert (home / "skills" / "bundle-local-skill" / "SKILL.md").exists()
    command = _launch_command(result.output)
    allowed = {
        arg.partition("=")[2] for arg in command if arg.startswith("--allowed-mcp-server-names=")
    }
    assert allowed == {"local", "oauth"}
    assert "ghost" not in command and "other" not in command
    assert command[-2:] == ["--prompt", "hello"]
    mcp_config = Path(command[command.index("--mcp-config") + 1])
    config = json.loads(mcp_config.read_text())["mcpServers"]
    assert config["local"] == {"command": "node", "args": ["server.js"], "env": {"CHECK": "hidden-env"}}
    assert config["oauth"]["command"] == "npx"
    _, package, url, *_ = config["oauth"]["args"]
    assert package.startswith("mcp-remote@")
    assert url == "https://provider.test/mcp"


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
@pytest.mark.parametrize("mode", ["native-skill", "routed-compact"])
def test_qwen_wsl_overlay_preserves_windows_system_layers(fake_vllm, monkeypatch, tmp_path, mode):
    system_var = "QWEN_CODE_SYSTEM_SETTINGS_PATH"
    defaults_var = "QWEN_CODE_SYSTEM_DEFAULTS_PATH"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.delenv("WSLENV", raising = False)
    monkeypatch.delenv(system_var, raising = False)
    monkeypatch.delenv(defaults_var, raising = False)
    monkeypatch.setattr(
        shutil, "which", lambda name, path = None: "/mnt/c/npm/qwen" if name == "qwen" else None,
    )
    if mode == "native-skill":
        windows_system = r"C:\ProgramData\qwen-code\settings.json"
        windows_defaults = r"C:\ProgramData\qwen-code\system-defaults.json"
        source = tmp_path / "source"
        source.mkdir()
        (source / "SKILL.md").write_text("---\nname: sample\ndescription: Sample skill.\n---\n")
        args = ["--skill", str(source)]
    else:
        windows_system = r"D:\Operator Config\settings.json"
        windows_defaults = r"D:\Operator Defaults\defaults.json"
        monkeypatch.setenv(system_var, windows_system)
        monkeypatch.setenv(defaults_var, windows_defaults)
        args = ["--url", BASE, "--compact-at", "0.8"]

    system = tmp_path / "windows-settings.json"
    original = {
        "security": {"allowedHttpHookUrls": ["https://ops.example.test/"]},
        "skills": {"directories": [r"C:\Ops\Qwen\skills"]},
        "context": {"autoCompactThreshold": 0.65},
    }
    system.write_text(json.dumps(original), encoding = "utf-8")
    windows_paths = {}

    def check_output(command, **kwargs):
        tool, mode, path = command
        assert tool == "wslpath"
        if mode == "-u":
            assert path == windows_system
            return str(system) + "\n"
        assert mode == "-w"
        local_path = Path(path)
        windows_path = str(PureWindowsPath(r"\\wsl.localhost\Ubuntu", *local_path.parts[1:]))
        windows_paths[windows_path] = local_path
        return windows_path + "\n"

    monkeypatch.setattr(subprocess, "check_output", check_output)
    result = _invoke("--no-launch", *args)

    assert result.exit_code == 0, result.output
    command = shlex.split(result.output.strip().splitlines()[-1])
    env = dict(assignment.split("=", 1) for assignment in command[:command.index("qwen")])
    overlay = json.loads(windows_paths[env[system_var]].read_text(encoding = "utf-8"))
    assert overlay.get("security") == original["security"]
    assert env[defaults_var] == windows_defaults
    assert {f"{system_var}/p", f"{defaults_var}/p"} <= set(env["WSLENV"].split(":"))
    assert json.loads(system.read_text(encoding = "utf-8")) == original
    if mode == "native-skill":
        existing, injected = overlay["skills"]["directories"]
        assert existing == original["skills"]["directories"][0]
        assert (windows_paths[injected] / "sample" / "SKILL.md").is_file()
        assert overlay["context"] == original["context"]
    else:
        assert overlay["context"]["autoCompactThreshold"] == 0.8
        assert overlay["skills"] == original["skills"]
