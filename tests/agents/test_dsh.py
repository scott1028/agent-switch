# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE
# Ported from unsloth_cli/tests/test_start.py (unsloth commit 8e11ba15e); see NOTICE.md.

"""`agent-switch dsh`: patch writing, command selection and permission modes."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

import agent_switch.start as start
from agent_switch.agents import (
    dsh as dsh_agent,
)
from agent_switch.core import (
    install as core_install,
    session as core_session,
)
from agent_switch.providers import vllm
from tests.cli_support import (
    BASE,
    KEY,
    MODEL,
    _SESSION_FLAGS,
    _assert_env_set,
    _capture_launch,
    _dsh_entries,
    _launch_command,
    _mcp_registry,
)
from tests.start_split import set_start_attr


@pytest.mark.parametrize("agent", ["dsh"])
@pytest.mark.parametrize("flag", ["--as-subagent", "--as-subagent=true", "--as-subagent=false"])
def test_unsupported_agents_reject_as_subagent(agent, flag):
    result = CliRunner().invoke(start.start_app, [agent, "--url", BASE, "--", flag])
    assert result.exit_code == 1
    assert f"--as-subagent is not supported for {agent}." in result.output


def test_dsh_rejects_an_unrelated_executable_before_connect(monkeypatch):
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: "/usr/bin/dsh")
    set_start_attr(monkeypatch, "is_deepseek_harness_executable", lambda _: False)
    set_start_attr(monkeypatch, "_connect",
        lambda *args, **kwargs: pytest.fail("the wrong dsh must be rejected before connection"),
    )

    result = CliRunner().invoke(start.start_app, ["dsh", "--provider", "vllm"])

    assert result.exit_code == 1
    assert "`/usr/bin/dsh` is not DeepSeek Harness" in result.output


def test_dsh_resolver_searches_past_an_unrelated_earlier_path_entry(monkeypatch, tmp_path):
    shadow_dir = tmp_path / "system-bin"
    harness_dir = tmp_path / "user-bin"
    shadow_dir.mkdir()
    harness_dir.mkdir()
    suffix = ".cmd" if os.name == "nt" else ""
    for directory in (shadow_dir, harness_dir):
        executable = directory / f"dsh{suffix}"
        executable.write_text("@echo off\n" if os.name == "nt" else "#!/bin/sh\n")
        if os.name != "nt":
            executable.chmod(0o755)

    monkeypatch.setenv("PATH", os.pathsep.join((str(shadow_dir), str(harness_dir))))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "missing-home")
    set_start_attr(monkeypatch, "is_deepseek_harness_executable",
        lambda executable: Path(executable).parent == harness_dir,
    )

    resolved = core_install._resolve_agent(
        "dsh",
        "npm install -g @deepseek-ai/dsh",
        core_install._which_with_install_dirs,
    )

    assert Path(resolved).parent == harness_dir


def test_dsh_carries_reasoning_and_warns_about_sampling(fake_vllm, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch", *_SESSION_FLAGS])
    assert result.exit_code == 0, result.output
    assert "can't send --temperature, --top-k itself" in result.output
    assert "--reasoning" not in result.output
    patch = tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE
    provider = yaml.safe_load(patch.read_text())[0]["config"]["providers"][dsh_agent._DSH_PROVIDER]
    assert provider["compat"]["thinkingFormat"] == "chat-template"
    assert provider["compat"]["chatTemplateKwargs"] == {"enable_thinking": False}
    assert "off" in provider["models"][0]["reasoningEfforts"]


# ── DeepSeek Harness (OpenAI /v1, key via env, ~/.dsh relocated) ─────
@pytest.fixture()
def dsh_patch(tmp_path):
    return tmp_path / "agent-switch.patch.yml"


def test_dsh_patch_writes_only_known_model_image_input(tmp_path):
    path = tmp_path / "agent-switch.patch.yml"
    dsh_agent.write_dsh_patch(
        BASE,
        {**MODEL, "supports_image": True},
        path,
        served_models = [
            {**MODEL, "supports_image": False},
            {"id": "text", "supports_image": False},
            {"id": "unknown"},
        ],
    )
    models = _dsh_entries(path)["llm-pi-ai"]["config"]["providers"]["agent-switch"]["models"]
    assert {model["id"]: model["input"] for model in models if "input" in model} == {
        MODEL["id"]: ["text", "image"], "text": ["text"],
    }


def test_write_dsh_patch_fresh(dsh_patch):
    dsh_agent.write_dsh_patch(BASE, MODEL, dsh_patch)
    entries = _dsh_entries(dsh_patch)
    assert set(entries) == {"llm-pi-ai", "agent-default-model"}
    assert entries["llm-pi-ai"]["name"] == "@deepseek-ai/dsh-llm-pi-ai"
    assert entries["agent-default-model"]["name"] == "@deepseek-ai/dsh-agent-default-model"
    provider = entries["llm-pi-ai"]["config"]["providers"]["agent-switch"]
    assert provider["api"] == "openai-completions"
    assert provider["baseURL"] == f"{BASE}/v1"
    assert provider["apiKeyEnv"] == "AGENT_SWITCH_API_KEY"
    assert "sk-test" not in dsh_patch.read_text()
    assert provider["compat"] == {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"}
    assert provider["models"] == [
        {"id": MODEL["id"], "contextWindow": MODEL["context_length"], "maxTokens": 32000}
    ]
    assert entries["agent-default-model"]["config"] == {
        "provider": "agent-switch",
        "model": MODEL["id"],
    }


def test_write_dsh_patch_points_the_session_rows_at_your_dsh_home(dsh_patch, tmp_path):
    user_dsh = tmp_path / "user-home" / ".dsh"
    dsh_agent.write_dsh_patch(BASE, MODEL, dsh_patch, session_home = user_dsh)
    entries = _dsh_entries(dsh_patch)
    # A patch row replaces its row's whole config (deepseek-harness docs/architecture.md:25), and
    # neither base row carries another key (packages/bundle/base/cordis.patch.yml:138-147).
    assert entries["session-persistence-jsonl"] == {
        "id": "session-persistence-jsonl", "config": {"root": str(user_dsh / "sessions")},
    }
    assert entries["attachment-local"] == {"id": "attachment-local", "config": {"dshHome": str(user_dsh)}}


def test_write_dsh_patch_without_window_omits_limits(dsh_patch):
    dsh_agent.write_dsh_patch(BASE, {"id": "org/unknown-window"}, dsh_patch)
    provider = _dsh_entries(dsh_patch)["llm-pi-ai"]["config"]["providers"]["agent-switch"]
    assert provider["models"] == [{"id": "org/unknown-window"}]


def test_write_dsh_patch_lists_served_models(dsh_patch):
    served_models = [
        {"id": MODEL["id"], "context_length": 250000},
        {"id": "other", "context_length": 8192},
    ]
    dsh_agent.write_dsh_patch(
        BASE,
        MODEL,
        dsh_patch,
        {"chat_template_kwargs": {"enable_thinking": False}},
        served_models = served_models,
    )
    entries = _dsh_entries(dsh_patch)
    provider = entries["llm-pi-ai"]["config"]["providers"]["agent-switch"]
    reasoning_efforts = {
        "off": None,
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }
    # The connected entry keeps the loaded/--context-length window, not the listing's, and
    # the reasoning levels that carry the template kwargs ride on every row.
    assert provider["models"] == [
        {
            "id": MODEL["id"],
            "contextWindow": MODEL["context_length"],
            "maxTokens": 32000,
            "reasoningEfforts": reasoning_efforts,
        },
        {
            "id": "other",
            "contextWindow": 8192,
            "maxTokens": 2048,
            "reasoningEfforts": reasoning_efforts,
        },
    ]
    assert entries["agent-default-model"]["config"]["model"] == MODEL["id"]


def test_write_dsh_patch_is_idempotent_and_follows_the_server(dsh_patch, capsys):
    dsh_agent.write_dsh_patch(BASE, MODEL, dsh_patch)
    before = dsh_patch.read_text()
    capsys.readouterr()
    dsh_agent.write_dsh_patch(BASE, MODEL, dsh_patch)
    assert dsh_patch.read_text() == before
    assert "Updated" not in capsys.readouterr().out
    # agent-switch owns this file: a new server or model replaces the old one, it does not pile up.
    dsh_agent.write_dsh_patch("http://127.0.0.1:9999", {"id": "other"}, dsh_patch)
    entries = _dsh_entries(dsh_patch)
    provider = entries["llm-pi-ai"]["config"]["providers"]["agent-switch"]
    assert provider["baseURL"] == "http://127.0.0.1:9999/v1"
    assert provider["models"] == [{"id": "other"}]
    assert entries["agent-default-model"]["config"]["model"] == "other"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ["dsh", "web"]),
        (["--no-open"], ["dsh", "web", "--no-open"]),
        (["--port", "3099"], ["dsh", "web", "--port", "3099"]),
        (["--profile", "headless", "fix the bug"], ["dsh", "--profile", "headless", "fix the bug"]),
        (["--profile=headless", "fix"], ["dsh", "--profile=headless", "fix"]),
        (
            ["plugin", "--profile", "web", "add", "x"],
            ["dsh", "plugin", "--profile", "web", "add", "x"],
        ),
        (["web", "--no-open"], ["dsh", "web", "--no-open"]),
    ],
)
def test_dsh_command_selects_web_only_for_app_arguments(args, expected):
    assert dsh_agent._dsh_command(args) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # A bare profile name must stay first so dsh expands it to --profile <name>.
        ([], ["dsh", "web", "--patch", "P"]),
        (["--no-open"], ["dsh", "web", "--patch", "P", "--no-open"]),
        (["web", "--no-open"], ["dsh", "web", "--patch", "P", "--no-open"]),
        (
            ["--profile", "headless", "fix the bug"],
            ["dsh", "--patch", "P", "--profile", "headless", "fix the bug"],
        ),
        (["--profile=headless", "fix"], ["dsh", "--patch", "P", "--profile=headless", "fix"]),
        (["--dump-config"], ["dsh", "--patch", "P", "--dump-config"]),
        (
            ["--dump-config-schema", "--profile", "mine"],
            ["dsh", "--patch", "P", "--dump-config-schema", "--profile", "mine"],
        ),
        (
            ["--from-default-profile", "web", "--profile", "mine"],
            ["dsh", "--patch", "P", "--from-default-profile", "web", "--profile", "mine"],
        ),
        (
            ["--from-default-profile=web", "--profile", "mine"],
            ["dsh", "--patch", "P", "--from-default-profile=web", "--profile", "mine"],
        ),
        # --patch repeats and composes in order, so a caller's own overlay lands after ours
        # and wins only on the keys it sets; the agent-switch provider stays defined.
        (
            ["--patch", "mine.yml", "--profile", "headless"],
            ["dsh", "--patch", "P", "--patch", "mine.yml", "--profile", "headless"],
        ),
        (["--patch=mine.yml", "web"], ["dsh", "--patch", "P", "--patch=mine.yml", "web"]),
        # Nothing boots a profile here, so there is nothing for an overlay to apply to.
        (
            ["plugin", "--profile", "web", "add", "x"],
            ["dsh", "plugin", "--profile", "web", "add", "x"],
        ),
        (["-V"], ["dsh", "-V"]),
        (["--version"], ["dsh", "--version"]),
    ],
)
def test_dsh_command_places_the_patch_where_dsh_parses_it(args, expected):
    assert dsh_agent._dsh_command(args, "P") == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # --dump-config-schema prints the schema without mounting, so it boots no profile.
        (["dsh", "--patch", "P", "--profile", "mine", "--dump-config-schema"], None),
        (["dsh", "web", "--patch", "P", "--dump-config-schema"], None),
        (["dsh", "--patch", "P", "--from-default-profile", "web", "--profile", "mine"], "mine"),
    ],
)
def test_dsh_boot_profile_reads_every_launcher_option(command, expected):
    assert dsh_agent._get_dsh_boot_profile(command) == expected


def test_connect_dsh_no_launch(fake_vllm, tmp_path):
    yaml = pytest.importorskip("yaml")
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "AGENT_SWITCH_API_KEY", KEY)
    home = tmp_path / "agents" / "dsh"
    _assert_env_set(result.output, "DSH_HOME", str(home))
    _assert_env_set(result.output, "DSH_TELEMETRY_DISABLED", "1")
    patch = home / "agent-switch.patch.yml"
    assert _launch_command(result.output) == ["dsh", "web", "--patch", str(patch)]
    entries = {entry["id"]: entry for entry in yaml.safe_load(patch.read_text())}
    assert entries["agent-default-model"]["config"] == {
        "provider": "agent-switch",
        "model": MODEL["id"],
    }
    assert entries["llm-pi-ai"]["config"]["providers"]["agent-switch"]["baseURL"] == f"{BASE}/v1"
    # dsh 0.1.7 imports a settings.yaml into the profile only after boot, so none is written.
    assert not (home / "settings.yaml").exists()


@pytest.mark.parametrize("supports_image, forwarded, should_route_acp", [
    (True, ("--profile", "acp"), True),
    (True, ("--patch", "mine.yml", "--profile=acp"), True),
    (False, ("--profile=acp",), False),
    (None, ("--profile=acp",), False),
    (True, ("--profile=headless",), False),
    (True, ("web", "--", "--profile=acp"), False),
    (True, ("--profile=acp", "--dump-config"), False),
])
def test_dsh_routes_acp_only_for_the_booted_profile_and_vision_model(
    fake_vllm, tmp_path, monkeypatch, supports_image, forwarded, should_route_acp,
):
    metadata = {"supports_image": supports_image} if supports_image is not None else {}
    monkeypatch.setattr(vllm, "models", lambda *args: [{**MODEL, "loaded": True, **metadata}])

    result = CliRunner().invoke(
        start.start_app, ["dsh", "--url", BASE, "--no-launch", "--", *forwarded],
    )
    assert result.exit_code == 0, result.output
    patch = tmp_path / "agents" / "dsh" / "agent-switch.patch.yml"
    entries = _dsh_entries(patch)
    if should_route_acp:
        assert entries.get("acp") == {
            "id": "acp", "config": {"provider": "agent-switch", "model": MODEL["id"]},
        }
        [model] = entries["llm-pi-ai"]["config"]["providers"]["agent-switch"]["models"]
        assert model.get("input") == ["text", "image"]
    else:
        assert "acp" not in entries
    if "mine.yml" in forwarded:
        assert _launch_command(result.output) == ["dsh", "--patch", str(patch), *forwarded]


@pytest.mark.parametrize("is_configured", [False, True])
def test_dsh_url_keeps_its_history_in_your_dsh_home(fake_vllm, tmp_path, monkeypatch, is_configured):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    user_dsh = user_home / ".dsh"
    if is_configured:
        user_dsh = tmp_path / "custom-dsh"
        monkeypatch.setenv("DSH_HOME", str(user_dsh))
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / "dsh"
    entries = _dsh_entries(home / dsh_agent._DSH_PATCH_FILE)
    assert entries["session-persistence-jsonl"]["config"] == {"root": str(user_dsh / "sessions")}
    assert entries["attachment-local"]["config"] == {"dshHome": str(user_dsh)}
    # Profiles, plugins and credentials stay in the session's own DSH_HOME.
    _assert_env_set(result.output, "DSH_HOME", str(home))
    # dsh makes the root on its first write (session-persistence-jsonl/src/index.ts:96-101).
    assert not user_dsh.exists()


@pytest.mark.parametrize(("where", "row", "is_warned"), [
    ("home", "session-persistence-jsonl", True),
    ("profile", "attachment-local", True),
    # Another profile's layer, a row the session leaves alone, and a file dsh itself would reject.
    ("other-profile", "session-persistence-jsonl", False),
    ("home", "skill-filesystem", False),
    ("home", None, False),
])
def test_dsh_url_warns_when_your_patch_sets_the_session_rows(fake_vllm, tmp_path, monkeypatch, where, row, is_warned):
    user_dsh = _dsh_user_home(tmp_path, monkeypatch) / ".dsh"
    # Your tweak layers, applied after every bundle layer (deepseek-harness
    # packages/boot/app-boot/README.md:61); the session's own DSH_HOME never reads them.
    path = {
        "home": user_dsh / "cordis.patch.yml",
        "profile": user_dsh / "profiles" / "web" / "cordis.patch.yml",
        "other-profile": user_dsh / "profiles" / "headless" / "cordis.patch.yml",
    }[where]
    path.parent.mkdir(parents = True)
    path.write_text(
        f"- id: {row}\n  config:\n    root: !!js process.env.MY_ROOT ?? '/x'\n    compression: none\n"
        if row else "- id: [unclosed\n"
    )
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert ("Warning" in result.stderr and str(path) in result.stderr) == is_warned, result.stderr


def test_dsh_url_keeps_its_own_history_for_a_windows_dsh_under_wsl(fake_vllm, tmp_path, monkeypatch):
    set_start_attr(monkeypatch, "_wsl_windows_executable", lambda _: "/mnt/c/npm/dsh.cmd")
    set_start_attr(monkeypatch, "_wsl_windows_path", str)
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    entries = _dsh_entries(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert "session-persistence-jsonl" not in entries and "attachment-local" not in entries
    assert "history" in result.stderr


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_dsh_under_wsl_gets_the_windows_patch_path(fake_vllm, monkeypatch):
    # WSLENV translates DSH_HOME for a Windows dsh, but a path on the command line reaches
    # the Windows Node process verbatim, where a Linux path does not open.
    windows_path = r"\\wsl.localhost\Ubuntu\tmp\agent-switch.patch.yml"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    shim = "/mnt/c/Users/x/AppData/Roaming/npm/dsh"
    monkeypatch.setattr(shutil, "which", lambda _: shim)
    set_start_attr(monkeypatch, "is_deepseek_harness_executable", lambda _: True)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: windows_path)
    captured = _capture_launch(monkeypatch, ["dsh", "--url", BASE, "--", "--profile", "headless", "hi"])
    command = captured["command"]
    assert command[command.index("--patch") + 1] == windows_path, command


def test_dsh_yolo_sets_permission_mode(fake_vllm):
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "DSH_PERMISSION_MODE", "danger-full-access")


def test_dsh_without_yolo_pins_the_safe_permission_mode(fake_vllm):
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "DSH_PERMISSION_MODE", "workspace-write")


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["dsh", "--url", BASE], "workspace-write"),
        (["dsh", "--url", BASE, "--yolo"], "danger-full-access"),
    ],
)
def test_dsh_permission_mode_overrides_an_inherited_bypass(
    argv, expected, fake_vllm, monkeypatch
):
    # dsh reads DSH_PERMISSION_MODE with ??, so merely omitting it would let a
    # danger-full-access exported in the parent shell survive a run without --yolo.
    monkeypatch.setenv("DSH_PERMISSION_MODE", "danger-full-access")
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/dsh")
    set_start_attr(monkeypatch, "is_deepseek_harness_executable", lambda _: True)
    captured = _capture_launch(monkeypatch, argv)
    assert captured["env"]["DSH_PERMISSION_MODE"] == expected


def test_start_dsh_forwards_reasoning_effort(fake_vllm, monkeypatch):
    # --reasoning-effort is a shared option: it must reach the dsh config rather than
    # pass through to `dsh web`, which does not accept it.
    yaml = pytest.importorskip("yaml")
    captured = {}
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/dsh")
    set_start_attr(monkeypatch, "is_deepseek_harness_executable", lambda _: True)

    def run(
        command,
        env = None,
        **kwargs,
    ):
        captured["command"] = command
        captured["patch"] = Path(command[command.index("--patch") + 1]).read_text()
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(subprocess, "run", run)

    result = CliRunner().invoke(
        start.start_app,
        ["dsh", "--url", BASE, "--model", MODEL["id"], "--reasoning-effort", "high"],
    )
    assert result.exit_code == 0, result.output
    assert "--reasoning-effort" not in captured["command"]
    provider = yaml.safe_load(captured["patch"])[0]["config"]["providers"][dsh_agent._DSH_PROVIDER]
    assert provider["compat"]["chatTemplateKwargs"] == {"reasoning_effort": "high"}


# ── the user's own AGENTS.md and skills linked into the session DSH home ──


def _dsh_user_home(tmp_path, monkeypatch) -> Path:
    # Point the user's home and DSH home at tmp dirs; dsh ~-expands through HOME.
    home = tmp_path / "user-home"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("DSH_HOME", raising = False)
    return home


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_dsh_user_resources_links_agents_md_and_skills(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills" / "my-skill").mkdir(parents = True)
    (source / "skills" / "my-skill" / "SKILL.md").write_text("skill body\n")
    (source / "AGENTS.md").write_text("user instructions\n")
    for private in (".credentials.yaml", "settings.yaml", "sessions", "storages"):
        (source / private).write_text("keep me out\n")
    dsh_home = tmp_path / "session"

    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert (dsh_home / "AGENTS.md").is_symlink()
    assert (dsh_home / "skills").is_symlink()
    assert (dsh_home / "AGENTS.md").resolve() == (source / "AGENTS.md").resolve()
    assert (dsh_home / "skills").resolve() == (source / "skills").resolve()
    assert (dsh_home / "AGENTS.md").read_text() == "user instructions\n"
    assert (dsh_home / "skills" / "my-skill" / "SKILL.md").read_text() == "skill body\n"
    for private in (".credentials.yaml", "settings.yaml", "sessions", "storages"):
        assert not (dsh_home / private).exists()
    manifest = json.loads((dsh_home / dsh_agent._DSH_USER_RESOURCES_MANIFEST).read_text())
    assert manifest == {"entries": ["AGENTS.md", "skills"]}


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks and ~ expansion")
def test_write_dsh_user_resources_uses_the_inherited_dsh_home(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    configured = tmp_path / "custom-dsh"
    configured.mkdir()
    (configured / "AGENTS.md").write_text("custom\n")
    monkeypatch.setenv("DSH_HOME", str(configured))
    dsh_home = tmp_path / "session"

    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert (dsh_home / "AGENTS.md").resolve() == (configured / "AGENTS.md").resolve()

    # dsh ~-expands DSH_HOME, so the source follows it; a gone entry is not recreated.
    (user_home / "tilde-dsh" / "skills").mkdir(parents = True)
    monkeypatch.setenv("DSH_HOME", "~/tilde-dsh")
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert not (dsh_home / "AGENTS.md").exists()
    assert (dsh_home / "skills").resolve() == (user_home / "tilde-dsh" / "skills").resolve()


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_dsh_user_resources_refuses_the_session_as_its_own_source(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    (user_home / ".dsh").mkdir(parents = True)
    (user_home / ".dsh" / "AGENTS.md").write_text("real home\n")
    dsh_home = tmp_path / "session"
    monkeypatch.setenv("DSH_HOME", str(dsh_home))

    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert (dsh_home / "AGENTS.md").resolve() == (user_home / ".dsh" / "AGENTS.md").resolve()


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_dsh_user_resources_refreshes_a_persisted_session(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills").mkdir(parents = True)
    (source / "AGENTS.md").write_text("one\n")
    dsh_home = tmp_path / "session"
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)
    assert (dsh_home / "AGENTS.md").is_symlink()

    (source / "AGENTS.md").unlink()
    # A link that went stale between runs is replaced, not left dangling.
    (dsh_home / "skills").unlink()
    (dsh_home / "skills").symlink_to(tmp_path / "gone")

    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert not (dsh_home / "AGENTS.md").exists()
    assert (dsh_home / "skills").resolve() == (source / "skills").resolve()
    manifest = json.loads((dsh_home / dsh_agent._DSH_USER_RESOURCES_MANIFEST).read_text())
    assert manifest == {"entries": ["skills"]}


def test_write_dsh_user_resources_keeps_session_owned_entries(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills").mkdir(parents = True)
    (source / "AGENTS.md").write_text("user\n")
    dsh_home = tmp_path / "session"
    dsh_home.mkdir()
    (dsh_home / "AGENTS.md").write_text("session\n")
    (dsh_home / "skills").mkdir(parents = True)
    (dsh_home / "skills" / "mine.txt").write_text("mine\n")

    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert not (dsh_home / "AGENTS.md").is_symlink()
    assert (dsh_home / "AGENTS.md").read_text() == "session\n"
    assert (dsh_home / "skills" / "mine.txt").read_text() == "mine\n"
    manifest = json.loads((dsh_home / dsh_agent._DSH_USER_RESOURCES_MANIFEST).read_text())
    assert manifest == {"entries": []}


def test_write_dsh_user_resources_falls_back_to_copy_and_junction(tmp_path, monkeypatch, capsys):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills").mkdir(parents = True)
    (source / "AGENTS.md").write_text("user\n")
    dsh_home = tmp_path / "session"

    def refuse_symlinks(self, target, target_is_directory = False):
        raise OSError("this filesystem does not allow symlinks")

    monkeypatch.setattr(Path, "symlink_to", refuse_symlinks)
    junctions = []

    def make_junction(source, target):
        junctions.append((source, target))
        return True

    set_start_attr(monkeypatch, "_create_directory_junction", make_junction)
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert (dsh_home / "AGENTS.md").is_file() and not (dsh_home / "AGENTS.md").is_symlink()
    assert (dsh_home / "AGENTS.md").read_text() == "user\n"
    assert junctions == [(source / "skills", dsh_home / "skills")]
    assert capsys.readouterr().err == ""

    # When both link forms fail for skills, warn once and keep the rest.
    set_start_attr(monkeypatch, "_create_directory_junction", lambda source, target: False)
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert not (dsh_home / "skills").exists()
    assert "couldn't link" in capsys.readouterr().err
    manifest = json.loads((dsh_home / dsh_agent._DSH_USER_RESOURCES_MANIFEST).read_text())
    assert manifest == {"entries": ["AGENTS.md"]}


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_write_dsh_user_resources_clears_links_for_a_windows_dsh_under_wsl(
    tmp_path, monkeypatch, capsys
):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills").mkdir(parents = True)
    (source / "AGENTS.md").write_text("user\n")
    dsh_home = tmp_path / "session"
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)
    assert (dsh_home / "AGENTS.md").is_symlink()

    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/mnt/c/npm/dsh")
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = False)

    assert not (dsh_home / "AGENTS.md").exists()
    assert not (dsh_home / "skills").exists()
    assert not (dsh_home / dsh_agent._DSH_USER_RESOURCES_MANIFEST).exists()
    assert "AGENTS.md and skills won't load" in capsys.readouterr().err
    # dsh-tui refuses a Windows launcher under WSL, so its session still gets the links.
    dsh_agent.write_dsh_user_resources(dsh_home, is_tui = True)
    assert (dsh_home / "AGENTS.md").is_symlink()
    assert (dsh_home / "skills").is_symlink()


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_write_dsh_user_resources_stays_quiet_under_wsl_without_user_resources(
    tmp_path, monkeypatch, capsys
):
    # Warning only when there is something the session would have lost.
    _dsh_user_home(tmp_path, monkeypatch)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/mnt/c/npm/dsh")

    dsh_agent.write_dsh_user_resources(tmp_path / "session", is_tui = False)

    assert capsys.readouterr().err == ""
    assert not (tmp_path / "session").exists()


@pytest.mark.skipif(os.name == "nt", reason = "POSIX ephemeral sessions and symlinks")
@pytest.mark.parametrize(("agent", "is_tui"), [("dsh", False), ("dsh-tui", True)])
def test_ephemeral_session_removal_deletes_only_the_links(agent, is_tui, tmp_path, monkeypatch):
    # The ephemeral launch home goes with shutil.rmtree; that must drop the links into the
    # user's real ~/.dsh, never what they point at.
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills" / "my-skill").mkdir(parents = True)
    (source / "skills" / "my-skill" / "SKILL.md").write_text("skill body\n")
    (source / "AGENTS.md").write_text("user instructions\n")
    set_start_attr(monkeypatch, "_agents_config_root", lambda: tmp_path / "agents")

    with core_session._session_config(agent, True) as home:
        dsh_home = home / ".dsh" if is_tui else home
        dsh_agent.write_dsh_user_resources(dsh_home, is_tui = is_tui)
        assert (dsh_home / "AGENTS.md").is_symlink()
        assert (dsh_home / "skills").is_symlink()
        assert (dsh_home / "skills" / "my-skill" / "SKILL.md").read_text() == "skill body\n"

    assert not home.exists()
    assert (source / "AGENTS.md").read_text() == "user instructions\n"
    assert (source / "skills" / "my-skill" / "SKILL.md").read_text() == "skill body\n"


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_dsh_no_launch_links_user_resources_into_the_session(fake_vllm, tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    source = user_home / ".dsh"
    (source / "skills" / "my-skill").mkdir(parents = True)
    (source / "AGENTS.md").write_text("user instructions\n")

    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])

    assert result.exit_code == 0, result.output
    dsh_home = tmp_path / "agents" / "dsh"
    assert (dsh_home / "AGENTS.md").resolve() == (source / "AGENTS.md").resolve()
    assert (dsh_home / "skills").resolve() == (source / "skills").resolve()


# ── --mcp / --mcp-all: session-only MCP mounting ─────────────────────


def _dsh_mcp_rows(patch_path):
    yaml = pytest.importorskip("yaml")
    rows = [entry["insert"] for entry in yaml.safe_load(patch_path.read_text()) if "insert" in entry]
    assert len(rows) <= 1
    return {row["id"]: row for row in rows[0]} if rows else {}


def test_connect_dsh_mcp_inserts_one_row_per_server(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    _mcp_registry()
    result = CliRunner().invoke(
        start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp", "context7", "--mcp", "github"]
    )
    assert result.exit_code == 0, result.output
    rows = _dsh_mcp_rows(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert set(rows) == {"agent-switch-mcp-context7", "agent-switch-mcp-github"}
    assert rows["agent-switch-mcp-context7"]["name"] == "@deepseek-ai/dsh-mcp-client"
    assert rows["agent-switch-mcp-context7"]["config"] == {
        "transport": "stdio",
        "serverName": "context7",
        "command": "npx",
        "args": ["-y", "@upstash/context7-mcp"],
        "env": {},
    }
    assert rows["agent-switch-mcp-github"]["config"] == {
        "transport": "streamable-http",
        "serverName": "github",
        "url": "https://api.githubcopilot.com/mcp/",
        "headers": {"Authorization": "Bearer gh-secret"},
    }
    assert "gh-secret" not in result.output


def test_connect_dsh_mcp_all_mounts_every_registry_server(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp-all"])
    assert result.exit_code == 0, result.output
    rows = _dsh_mcp_rows(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert set(rows) == {"agent-switch-mcp-context7", "agent-switch-mcp-github"}


def test_connect_dsh_mcp_url_mounts_without_a_registry(fake_vllm, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp-url", "ev:http://127.0.0.1:18331/mcp"]
    )
    assert result.exit_code == 0, result.output
    rows = _dsh_mcp_rows(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert rows["agent-switch-mcp-ev"]["config"] == {
        "transport": "streamable-http",
        "serverName": "ev",
        "url": "http://127.0.0.1:18331/mcp",
        "headers": {},
    }


@pytest.mark.parametrize("is_routed", [True, False])
def test_dsh_mcp_row_id_does_not_replace_built_in_mcp_resources(fake_vllm, tmp_path, monkeypatch, is_routed):
    # dsh-base inserts its own top-level `mcp-resources` row; a later row with that id replaces it.
    if not is_routed:
        _native_no_connect_dsh(monkeypatch)
    result = CliRunner().invoke(start.start_app, [
        "dsh", *(["--url", BASE] if is_routed else []), "--no-launch",
        "--mcp-url", "resources:http://127.0.0.1:18331/mcp",
    ])
    assert result.exit_code == 0, result.output
    session = tmp_path / "agents" / ("dsh" if is_routed else "dsh-native")
    rows = _dsh_mcp_rows(session / dsh_agent._DSH_PATCH_FILE)
    assert list(rows) == ["agent-switch-mcp-resources"]
    assert rows["agent-switch-mcp-resources"]["config"]["serverName"] == "resources"


@pytest.mark.parametrize("routed", [True, False])
@pytest.mark.parametrize(("length", "should_fail"), [(32, False), (33, True)])
def test_dsh_mcp_server_name_is_capped_at_32(routed, length, should_fail, fake_vllm, monkeypatch):
    # dsh-mcp-client accepts only a serverName matching /^[A-Za-z0-9_-]{1,32}$/.
    if not routed:
        _native_no_connect_dsh(monkeypatch)
    name = "n" * length
    route = ["--url", BASE] if routed else []
    result = CliRunner().invoke(
        start.start_app,
        ["dsh", *route, "--no-launch", "--mcp-url", f"{name}:http://127.0.0.1:18331/mcp"],
    )
    if should_fail:
        assert result.exit_code == 1, result.output
        assert name in result.output and "32" in result.output
        assert fake_vllm == []
    else:
        assert result.exit_code == 0, result.output


def test_dsh_long_registry_mcp_name_points_at_the_registry(fake_vllm):
    # A --mcp/--mcp-all name comes from the registry, where NAME:... cannot rename it.
    name = "n" * 33
    registry = _mcp_registry({name: {"type": "http", "url": "http://127.0.0.1:9/mcp"}})
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp", name])
    assert result.exit_code == 1, result.output
    assert f"rename it in {registry}" in result.output.replace("\n", "")
    assert fake_vllm == []


def test_connect_dsh_mcp_stdio_mounts_without_a_registry(fake_vllm, tmp_path):
    result = CliRunner().invoke(
        start.start_app,
        ["dsh", "--url", BASE, "--no-launch", "--mcp-stdio", "ev:npx -y @modelcontextprotocol/server-everything@2026.8.31"],
    )
    assert result.exit_code == 0, result.output
    rows = _dsh_mcp_rows(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert rows["agent-switch-mcp-ev"]["config"] == {
        "transport": "stdio",
        "serverName": "ev",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-everything@2026.8.31"],
        "env": {},
    }


def test_connect_dsh_mcp_stdio_shell_form(fake_vllm, tmp_path, monkeypatch):
    # fake_vllm stubs shutil.which to None; the shell form needs bash found.
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/bin/bash" if name == "bash" else None)
    result = CliRunner().invoke(
        start.start_app,
        ["dsh", "--url", BASE, "--no-launch", "--mcp-stdio", 'ev="npx -y @modelcontextprotocol/server-everything@2026.8.31"'],
    )
    assert result.exit_code == 0, result.output
    rows = _dsh_mcp_rows(tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE)
    assert rows["agent-switch-mcp-ev"]["config"] == {
        "transport": "stdio",
        "serverName": "ev",
        "command": "bash",
        "args": ["-lc", "exec npx -y @modelcontextprotocol/server-everything@2026.8.31"],
        "env": {},
    }


def test_connect_dsh_without_mcp_flags_has_no_insert_row(fake_vllm, tmp_path):
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    patch = tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE
    assert _dsh_mcp_rows(patch) == {}


def test_dsh_mcp_state_cleared_on_rerun_without_flags(fake_vllm, tmp_path, monkeypatch):
    # The patch is rewritten whole, so a run without MCP flags drops the insert row again.
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    patch = tmp_path / "agents" / "dsh" / dsh_agent._DSH_PATCH_FILE
    assert _dsh_mcp_rows(patch)
    result = CliRunner().invoke(start.start_app, ["dsh", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert _dsh_mcp_rows(patch) == {}


def test_dsh_mcp_with_as_subagent_fails(fake_vllm):
    _mcp_registry()
    result = CliRunner().invoke(
        start.start_app, ["dsh", "--url", BASE, "--no-launch", "--mcp", "context7", "--", "--as-subagent"]
    )
    assert result.exit_code == 1
    assert "--as-subagent is not supported for dsh." in result.output


# ── Native launch (no --url/--provider) ──────────────────────────────


def _native_no_connect_dsh(monkeypatch):
    set_start_attr(monkeypatch, "_connect",
        lambda *args, **kwargs: pytest.fail("native launch must not connect"),
    )


def test_native_dsh_bare_passes_no_patch(fake_vllm, monkeypatch):
    _native_no_connect_dsh(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["dsh", "web"]
    assert "DSH_HOME" not in result.output


def test_native_dsh_mcp_patch_holds_only_the_insert_row(fake_vllm, tmp_path, monkeypatch):
    _native_no_connect_dsh(monkeypatch)
    result = CliRunner().invoke(
        start.start_app, ["dsh", "--no-launch", "--mcp-stdio", "ev:npx everything"]
    )
    assert result.exit_code == 0, result.output
    patch = tmp_path / "agents" / "dsh-native" / "agent-switch.patch.yml"
    assert _launch_command(result.output) == ["dsh", "web", "--patch", str(patch)]
    rows = _dsh_mcp_rows(patch)
    assert list(rows) == ["agent-switch-mcp-ev"]
    assert rows["agent-switch-mcp-ev"]["config"]["command"] == "npx"
    assert "DSH_HOME" not in result.output


def test_native_dsh_yolo_sets_only_the_permission_mode(fake_vllm, monkeypatch):
    _native_no_connect_dsh(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch", "--yolo"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "DSH_PERMISSION_MODE", "danger-full-access")
    assert "DSH_HOME" not in result.output


@pytest.mark.parametrize(
    "flag",
    [
        ["--model", "org/model"],
        ["--compact-at", "0.8"],
        ["--no-persist"],
        ["--persist"],
        ["--max-tokens", "4096"],
    ],
)
def test_native_dsh_refuses_local_only_flags(fake_vllm, monkeypatch, flag):
    _native_no_connect_dsh(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch", *flag])
    assert result.exit_code == 1
    assert "needs --url or --provider" in result.output


def _get_dsh_skill_snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")}


@pytest.fixture
def dsh_skill_sources(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    dsh_home = user_home / "custom-dsh"
    (dsh_home / "profiles" / "web").mkdir(parents = True)
    (dsh_home / "profiles" / "web" / "cordis.patch.yml").write_text(
        "- id: skill-filesystem\n  config:\n    watch: false\n"
    )
    (dsh_home / ".credentials.yaml").write_text("user-key: fake\n")
    for root in [dsh_home / "skills", user_home / ".agents" / "skills"]:
        for name in ["shared", "user-only"]:
            (root / name).mkdir(parents = True)
            (root / name / "SKILL.md").write_text(f"---\nname: {name}\n---\nUSER\n")
    source = tmp_path / "skill sources" / "shared"
    (source / "scripts").mkdir(parents = True)
    (source / "SKILL.md").write_text("---\nname: shared\n---\nINJECTED\n")
    (source / "scripts" / "run.py").write_text("print('injected')\n")
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    before_home = _get_dsh_skill_snapshot(user_home)
    before_source = _get_dsh_skill_snapshot(source)
    yield dsh_home, source
    assert _get_dsh_skill_snapshot(user_home) == before_home
    assert _get_dsh_skill_snapshot(source) == before_source


@pytest.mark.parametrize("has_mcp", [False, True])
@pytest.mark.parametrize("profile", ["web", "headless"])
def test_native_dsh_skill_patch_is_additive_and_clears(fake_vllm, tmp_path, monkeypatch, dsh_skill_sources, has_mcp, profile):
    yaml = pytest.importorskip("yaml")
    _, source = dsh_skill_sources
    _native_no_connect_dsh(monkeypatch)
    args = ["dsh", "--no-launch"]
    forwarded = ["--", "--profile", "headless", "hello"] if profile == "headless" else []
    baseline = CliRunner().invoke(start.start_app, [*args, *forwarded])
    assert baseline.exit_code == 0, baseline.output
    session = tmp_path / "agents" / "dsh-native"
    root = session / "skills-injected"
    patch = session / dsh_agent._DSH_PATCH_FILE
    assert not patch.exists()
    mcp_flags = ["--mcp-stdio", "ev:npx everything"] if has_mcp else []
    result = CliRunner().invoke(start.start_app, [
        *args, *mcp_flags, "--skill", str(source), "--skill", f"renamed:{source}", *forwarded,
    ])
    assert result.exit_code == 0, result.output
    rows = yaml.safe_load(patch.read_text())
    assert {"id": "skill-filesystem", "disabled": False, "config": {"customSkillDirs": [str(root)]}} in rows
    assert len(rows) == 1 + has_mcp
    assert bool(_dsh_mcp_rows(patch)) is has_mcp
    command = _launch_command(baseline.output)
    at = 2 if profile == "web" else 1
    command[at:at] = ["--patch", str(patch)]
    assert _launch_command(result.output) == command
    assert "DSH_HOME" not in result.output
    assert (root / "shared").is_symlink() and (root / "shared").resolve() == source
    assert (root / "renamed" / "SKILL.md").read_text() == "---\nname: renamed\n---\nINJECTED\n"
    assert (root / "renamed" / "scripts").resolve() == source / "scripts"
    without_skills = CliRunner().invoke(start.start_app, [*args, *mcp_flags, *forwarded])
    assert without_skills.exit_code == 0, without_skills.output
    assert not (root / "shared").exists() and not (root / "renamed").exists()
    if has_mcp:
        assert len(yaml.safe_load(patch.read_text())) == 1 and _dsh_mcp_rows(patch)
    else:
        assert not patch.exists()
    bare = CliRunner().invoke(start.start_app, [*args, *forwarded])
    assert bare.exit_code == 0, bare.output
    assert _launch_command(bare.output) == _launch_command(baseline.output)
    assert not patch.exists()


def test_native_dsh_skill_set_injects_nested_skills(fake_vllm, tmp_path, monkeypatch, dsh_skill_sources):
    yaml = pytest.importorskip("yaml")
    _native_no_connect_dsh(monkeypatch)
    set_root = tmp_path / "set"
    alpha = set_root / "group" / "alpha"
    alpha.mkdir(parents = True)
    (alpha / "SKILL.md").write_text("Nested.\n")
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch", "--skill-set", str(set_root)])
    assert result.exit_code == 0, result.output
    session = tmp_path / "agents" / "dsh-native"
    root = session / "skills-injected"
    assert (root / "alpha").is_symlink() and (root / "alpha").resolve() == alpha
    rows = yaml.safe_load((session / dsh_agent._DSH_PATCH_FILE).read_text())
    assert {"id": "skill-filesystem", "disabled": False, "config": {"customSkillDirs": [str(root)]}} in rows


@pytest.mark.parametrize("should_persist", [False, True])
@pytest.mark.parametrize("profile", ["web", "headless"])
def test_routed_dsh_skill_patch_preserves_user_skills_and_clears(fake_vllm, tmp_path, dsh_skill_sources, should_persist, profile):
    yaml = pytest.importorskip("yaml")
    dsh_home, source = dsh_skill_sources
    args = ["dsh", "--url", BASE, "--no-launch", *(["--persist"] if should_persist else []),
            "--mcp-stdio", "ev:npx everything"]
    forwarded = ["--", "--profile", "headless", "hello"] if profile == "headless" else []
    baseline = CliRunner().invoke(start.start_app, [*args, *forwarded])
    assert baseline.exit_code == 0, baseline.output
    session = tmp_path / "agents" / "dsh"
    patch = session / dsh_agent._DSH_PATCH_FILE
    original_rows = yaml.safe_load(patch.read_text())
    root = session / "skills-injected"
    result = CliRunner().invoke(start.start_app, [
        *args, "--skill", str(source), "--skill", f"renamed:{source}", *forwarded,
    ])
    assert result.exit_code == 0, result.output
    rows = yaml.safe_load(patch.read_text())
    assert rows == [
        *original_rows,
        {"id": "skill-filesystem", "disabled": False, "config": {"customSkillDirs": [str(root)]}},
    ]
    assert _launch_command(result.output) == _launch_command(baseline.output)
    assert (session / "skills").resolve() == dsh_home / "skills"
    assert (session / "skills" / "user-only" / "SKILL.md").is_file()
    assert (root / "shared").resolve() == source
    assert (root / "renamed" / "SKILL.md").read_text() == "---\nname: renamed\n---\nINJECTED\n"
    cleared = CliRunner().invoke(start.start_app, [*args, *forwarded])
    assert cleared.exit_code == 0, cleared.output
    assert yaml.safe_load(patch.read_text()) == original_rows
    assert not (root / "shared").exists() and not (root / "renamed").exists()
    assert (session / "skills").resolve() == dsh_home / "skills"
    assert json.loads((root / ".agent-switch-skills.json").read_text()) == {"entries": []}


def test_routed_dsh_skill_set_injects_nested_skills(fake_vllm, tmp_path, dsh_skill_sources):
    yaml = pytest.importorskip("yaml")
    set_root = tmp_path / "set"
    alpha = set_root / "group" / "alpha"
    alpha.mkdir(parents = True)
    (alpha / "SKILL.md").write_text("Nested.\n")
    result = CliRunner().invoke(start.start_app, [
        "dsh", "--url", BASE, "--no-launch", "--skill-set", str(set_root),
    ])
    assert result.exit_code == 0, result.output
    session = tmp_path / "agents" / "dsh"
    root = session / "skills-injected"
    assert (root / "alpha").is_symlink() and (root / "alpha").resolve() == alpha
    rows = yaml.safe_load((session / dsh_agent._DSH_PATCH_FILE).read_text())
    assert {"id": "skill-filesystem", "disabled": False, "config": {"customSkillDirs": [str(root)]}} in rows


def test_dsh_skill_persisted_launch_clears_row_and_entries(fake_vllm, tmp_path, monkeypatch, dsh_skill_sources):
    _, source = dsh_skill_sources
    set_start_attr(monkeypatch, "_resolve_agent", lambda command, *_: command)
    args = ["dsh", "--url", BASE, "--persist"]
    first = _capture_launch(monkeypatch, [*args, "--skill", str(source)])
    session = tmp_path / "agents" / "dsh"
    patch = session / dsh_agent._DSH_PATCH_FILE
    root = session / "skills-injected"
    assert (root / "shared").resolve() == source
    assert _dsh_entries(patch)["skill-filesystem"]["config"] == {"customSkillDirs": [str(root)]}
    second = _capture_launch(monkeypatch, args)
    assert second["command"] == first["command"]
    assert second["env"]["DSH_HOME"] == first["env"]["DSH_HOME"] == str(session)
    assert "skill-filesystem" not in _dsh_entries(patch)
    assert not (root / "shared").exists()


def test_native_dsh_alias_carries_skill_patch(fake_vllm, tmp_path, monkeypatch, dsh_skill_sources):
    _, source = dsh_skill_sources
    _native_no_connect_dsh(monkeypatch)
    set_start_attr(monkeypatch, "_check_alias", lambda *_: None)
    result = CliRunner().invoke(start.start_app, ["dsh-x", "--no-launch", "--skill", str(source)])
    assert result.exit_code == 0, result.output
    patch = tmp_path / "agents" / "dsh-native" / dsh_agent._DSH_PATCH_FILE
    assert _launch_command(result.output) == [
        "bash", "-ic", 'dsh-x "$@"', "agent-switch", "web", "--patch", str(patch),
    ]
    assert _dsh_entries(patch)["skill-filesystem"]["config"] == {
        "customSkillDirs": [str(patch.parent / "skills-injected")],
    }


@pytest.mark.parametrize("is_routed", [False, True])
def test_dsh_skill_windows_entries_are_copies_and_paths_are_translated(fake_vllm, tmp_path, monkeypatch, dsh_skill_sources, is_routed):
    _, source = dsh_skill_sources
    set_start_attr(monkeypatch, "_wsl_windows_executable", lambda _: "/mnt/c/npm/dsh.cmd")
    calls = []
    translated = r"C:\session\skills-injected"

    def translate(path, command):
        calls.append((path, command))
        return translated if path.name == "skills-injected" else str(path)

    monkeypatch.setattr(dsh_agent, "_agent_config_path", translate)
    args = ["dsh", *(["--url", BASE] if is_routed else []), "--no-launch"]
    result = CliRunner().invoke(start.start_app, [*args, "--skill", str(source), "--skill", f"renamed:{source}"])
    assert result.exit_code == 0, result.output
    session = tmp_path / "agents" / ("dsh" if is_routed else "dsh-native")
    root = session / "skills-injected"
    patch = session / dsh_agent._DSH_PATCH_FILE
    assert _dsh_entries(patch)["skill-filesystem"]["config"] == {"customSkillDirs": [translated]}
    assert calls == [(root, ["dsh"]), (patch, ["dsh"])]
    for name in ["shared", "renamed"]:
        entry = root / name
        assert entry.is_dir() and not entry.is_symlink()
        assert all(not child.is_symlink() for child in entry.rglob("*"))
        assert (entry / "scripts" / "run.py").read_text() == "print('injected')\n"
    note = "Note: dsh runs as a Windows program, so injected skills are copied; restart to pick up edits."
    assert result.output.splitlines().count(note) == 1
    cleared = CliRunner().invoke(start.start_app, args)
    assert cleared.exit_code == 0, cleared.output
    assert note not in cleared.output
    assert not (root / "shared").exists() and not (root / "renamed").exists()


@pytest.mark.parametrize("is_routed", [False, True])
def test_dsh_invalid_skill_fails_before_connect(fake_vllm, tmp_path, monkeypatch, is_routed):
    _native_no_connect_dsh(monkeypatch)
    source = tmp_path / "missing"
    result = CliRunner().invoke(start.start_app, [
        "dsh", *(["--url", BASE] if is_routed else []), "--no-launch", "--skill", str(source),
    ])
    assert result.exit_code == 1
    assert str(source) in result.output and "holding SKILL.md" in result.output
    assert fake_vllm == []


def _write_dsh_tui_skill_profile(home):
    package = home / "profiles/dsh-tui/node_modules/@deepseek-harness-tui/dsh-tui"
    (package / "lib").mkdir(parents = True)
    (package / "lib/preset-patch.js").write_text("export const apply = () => {};\n")
    manifest = package / "package.json"
    manifest.write_text(json.dumps({
        "version": "0.17.0", "exports": {"./preset-patch": {"import": "./lib/preset-patch.js"}},
    }))
    return manifest


@pytest.fixture
def dsh_tui_skill_session(tmp_path, monkeypatch):
    user_home = _dsh_user_home(tmp_path, monkeypatch)
    native = user_home / "custom-dsh"
    _write_dsh_tui_skill_profile(native)
    monkeypatch.setenv("DSH_HOME", str(native))
    monkeypatch.delenv("DSH_TUI_PRESET", raising = False)
    source = tmp_path / "injected"
    (source / "scripts").mkdir(parents = True)
    (source / "SKILL.md").write_text("---\nname: shared\n---\nINJECTED\n")
    (source / "scripts/run.py").write_text("print('injected')\n")
    before = _get_dsh_skill_snapshot(source)
    with tempfile.TemporaryDirectory(prefix = "as-tui-", dir = tmp_path.parent) as directory:
        root = Path(directory) / "agents"
        set_start_attr(monkeypatch, "_agents_config_root", lambda: root)
        _write_dsh_tui_skill_profile(root / "dsh-tui/.dsh")
        yield native, source, root
    assert _get_dsh_skill_snapshot(source) == before


@pytest.mark.parametrize("agent", ["dsh-tui", "dst"])
@pytest.mark.parametrize("is_routed", [False, True])
@pytest.mark.parametrize("has_mcp", [False, True])
def test_dsh_tui_skills_patch_is_additive_and_clears(fake_vllm, dsh_tui_skill_session, agent, is_routed, has_mcp):
    native, source, config_root = dsh_tui_skill_session
    before = _get_dsh_skill_snapshot(native.parent)
    args = [agent, *(["--url", BASE] if is_routed else []), "--no-launch",
            *(["--mcp-stdio", "ev:npx everything"] if has_mcp else [])]
    baseline = CliRunner().invoke(start.start_app, args)
    assert baseline.exit_code == 0, baseline.output
    session = config_root / ("dsh-tui" if is_routed else "dsh-tui-native")
    patch = session / dsh_agent._DSH_PATCH_FILE
    root = session / "skills-injected"
    original = yaml.load(patch.read_text(), Loader = yaml.BaseLoader) if patch.exists() else []
    result = CliRunner().invoke(start.start_app, [*args, "--skill", str(source), "--skill", f"renamed:{source}"])
    assert result.exit_code == 0, result.output
    rows = yaml.load(patch.read_text(), Loader = yaml.BaseLoader)
    skill_rows = [row for row in rows if any(child.get("id", "").startswith("agent-switch-skills-") for child in row.get("insert", []))]
    assert skill_rows == [{"insert": [{
        "id": f"agent-switch-skills-{preset}",
        "name": "@deepseek-harness-tui/dsh-tui/preset-patch",
        "config": {"preset": preset, "config": {"skill-filesystem": {"customSkillDirs": [str(root)]}}},
    }]} for preset in ["standard", "ptc", "liangshen"]]
    assert [row for row in rows if row not in skill_rows] == original
    assert all(row.get("id") != "skill-filesystem" for row in rows)
    assert (root / "shared").resolve() == source
    assert (root / "renamed/SKILL.md").read_text() == "---\nname: renamed\n---\nINJECTED\n"
    hint = "Injected skills reach dsh-tui's standard, ptc and liangshen presets on dsh 0.1.7 or newer."
    assert result.output.splitlines().count(hint) == 1
    assert "DSH_HOME" not in result.output or is_routed
    cleared = CliRunner().invoke(start.start_app, args)
    assert cleared.exit_code == 0, cleared.output
    assert (yaml.load(patch.read_text(), Loader = yaml.BaseLoader) if patch.exists() else []) == original
    assert not (root / "shared").exists() and not (root / "renamed").exists()
    assert hint not in cleared.output
    assert _get_dsh_skill_snapshot(native.parent) == before


@pytest.mark.parametrize("agent", ["dsh-tui", "dst"])
@pytest.mark.parametrize("is_routed", [False, True])
@pytest.mark.parametrize("failure", ["missing", "no-export", "missing-target"])
def test_dsh_tui_skills_gate_requires_profile_export_and_target(fake_vllm, dsh_tui_skill_session, agent, is_routed, failure):
    native, source, root = dsh_tui_skill_session
    home = root / "dsh-tui/.dsh" if is_routed else native
    profile = home / "profiles/dsh-tui"
    package = profile / "node_modules/@deepseek-harness-tui/dsh-tui"
    manifest = package / "package.json"
    if failure == "missing":
        manifest.unlink()
    elif failure == "no-export":
        manifest.write_text('{"version":"0.14.0","exports":{}}')
    else:
        (package / "lib/preset-patch.js").unlink()
    before = _get_dsh_skill_snapshot(native.parent)
    args = [agent, *(["--url", BASE] if is_routed else []), "--no-launch"]
    result = CliRunner().invoke(start.start_app, [*args, "--skill", str(source)])
    assert result.exit_code == 1
    assert str(profile) in result.output
    if failure == "missing":
        assert "start dsh-tui once without --skill" in result.output
    else:
        assert "--skill/--skill-set needs dsh-tui 0.17 or newer" in result.output
        assert f"found {'0.14.0' if failure == 'no-export' else '0.17.0'}" in result.output
        if is_routed:
            assert "DSH_HOME=" in result.output and "dsh-tui update`." in result.output
        else:
            assert "; run `dsh-tui update`." in result.output
    session = root / ("dsh-tui" if is_routed else "dsh-tui-native")
    assert not (session / "skills-injected").exists()
    assert not (session / dsh_agent._DSH_PATCH_FILE).exists()
    assert "Injected skills reach" not in result.output
    bare = CliRunner().invoke(start.start_app, args)
    assert bare.exit_code == 0, bare.output
    assert _get_dsh_skill_snapshot(native.parent) == before


@pytest.mark.parametrize(("is_routed", "environment", "saved", "warned"), [
    (False, "cordis", None, "cordis"), (False, None, "minimal", "minimal"),
    (False, "ptc", "minimal", None), (False, "  ", "custom", "custom"),
    (True, "cordis", None, None), (True, "cordis", "minimal", "minimal"),
    (True, None, "liangshen", None), (True, None, "custom", "custom"),
])
def test_dsh_tui_skills_warn_about_effective_known_preset(fake_vllm, monkeypatch, dsh_tui_skill_session, is_routed, environment, saved, warned):
    native, source, root = dsh_tui_skill_session
    if environment is not None:
        monkeypatch.setenv("DSH_TUI_PRESET", environment)
    if saved is not None:
        home = root / "dsh-tui" if is_routed else native.parent
        (home / ".dsh-tui").mkdir(parents = True, exist_ok = True)
        (home / ".dsh-tui/agent-preset.json").write_text(json.dumps({"preset": saved}))
    before = _get_dsh_skill_snapshot(native.parent)
    result = CliRunner().invoke(start.start_app, [
        "dsh-tui", *(["--url", BASE] if is_routed else []), "--no-launch", "--skill", str(source),
    ])
    assert result.exit_code == 0, result.output
    warnings = [line for line in result.output.splitlines() if "injected skills do not reach" in line]
    assert warnings == ([] if warned is None else [
        f"Warning: injected skills do not reach dsh-tui preset {warned!r}; use standard, ptc or liangshen.",
    ])
    assert result.output.splitlines().count("Injected skills reach dsh-tui's standard, ptc and liangshen presets on dsh 0.1.7 or newer.") == 1
    assert _get_dsh_skill_snapshot(native.parent) == before


@pytest.mark.parametrize("is_routed", [False, True])
def test_dsh_tui_alias_refuses_skills_before_alias_probe(fake_vllm, monkeypatch, dsh_tui_skill_session, is_routed):
    _, source, _ = dsh_tui_skill_session
    set_start_attr(monkeypatch, "_check_alias", lambda *_: pytest.fail("alias must be refused first"))
    result = CliRunner().invoke(start.start_app, [
        "dsh-tui-personal", *(["--url", BASE] if is_routed else []), "--no-launch", "--skill", str(source),
    ])
    assert result.exit_code == 1
    assert "--skill and --skill-set are not supported for dsh-tui aliases" in result.output
    assert "own DSH_HOME and HOME" in result.output
    assert fake_vllm == []


def test_dsh_tui_alias_refuses_skill_set_before_alias_probe(fake_vllm, monkeypatch, dsh_tui_skill_session):
    _, source, _ = dsh_tui_skill_session
    set_start_attr(monkeypatch, "_check_alias", lambda *_: pytest.fail("alias must be refused first"))
    result = CliRunner().invoke(start.start_app, [
        "dsh-tui-personal", "--no-launch", "--skill-set", str(source),
    ])
    assert result.exit_code == 1
    assert "--skill and --skill-set are not supported for dsh-tui aliases" in result.output
    assert "own DSH_HOME and HOME" in result.output
    assert fake_vllm == []


@pytest.mark.parametrize("export", ["./lib/preset-patch.js", {"import": "./lib/preset-patch.js"}, {"default": "./lib/preset-patch.js"}])
def test_native_dsh_tui_skills_accept_runtime_export_shapes(fake_vllm, dsh_tui_skill_session, export):
    native, source, _ = dsh_tui_skill_session
    manifest = native / "profiles/dsh-tui/node_modules/@deepseek-harness-tui/dsh-tui/package.json"
    manifest.write_text(json.dumps({"version": "0.17.0", "exports": {"./preset-patch": export}}))
    result = CliRunner().invoke(start.start_app, ["dsh-tui", "--no-launch", "--skill", str(source)])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("configured", [False, True])
def test_native_dsh_tui_skills_gate_resolves_default_and_tilde_home(fake_vllm, monkeypatch, dsh_tui_skill_session, configured):
    native, source, _ = dsh_tui_skill_session
    (native / "profiles/dsh-tui/node_modules/@deepseek-harness-tui/dsh-tui/package.json").unlink()
    if configured:
        monkeypatch.setenv("DSH_HOME", "~/tilde-dsh")
    else:
        monkeypatch.delenv("DSH_HOME")
    _write_dsh_tui_skill_profile(native.parent / ("tilde-dsh" if configured else ".dsh"))
    result = CliRunner().invoke(start.start_app, ["dsh-tui", "--no-launch", "--skill", str(source)])
    assert result.exit_code == 0, result.output


def test_native_dsh_tui_windows_skill_entries_are_copies(fake_vllm, monkeypatch, dsh_tui_skill_session):
    _, source, root = dsh_tui_skill_session
    set_start_attr(monkeypatch, "_wsl_windows_executable",
        lambda command: "/mnt/c/npm/dsh-tui.cmd" if command[0] == "dsh-tui" else None,
    )
    set_start_attr(monkeypatch, "_wsl_windows_path", str)
    result = CliRunner().invoke(start.start_app, [
        "dsh-tui", "--no-launch", "--skill", str(source), "--skill", f"renamed:{source}",
    ])
    assert result.exit_code == 0, result.output
    for name in ["shared", "renamed"]:
        entry = root / "dsh-tui-native/skills-injected" / name
        assert entry.is_dir() and not entry.is_symlink()
        assert all(not path.is_symlink() for path in entry.rglob("*"))
    assert "Note: dsh-tui runs as a Windows program" in result.output


@pytest.mark.skipif(os.name == "nt", reason = "executes the POSIX update recipe")
def test_routed_dsh_tui_skills_update_command_preserves_session_env(fake_vllm, tmp_path, monkeypatch, dsh_tui_skill_session):
    _, source, root = dsh_tui_skill_session
    config_root = root / "session ' home"
    home = config_root / "dsh-tui"
    manifest = _write_dsh_tui_skill_profile(home / ".dsh")
    manifest.write_text('{"version":"0.14.0","exports":{}}')
    set_start_attr(monkeypatch, "_agents_config_root", lambda: config_root)
    monkeypatch.setenv("PNPM_HOME", "/inherited/pnpm")
    result = CliRunner().invoke(start.start_app, [
        "dsh-tui", "--url", BASE, "--no-launch", "--skill", str(source),
    ])
    assert result.exit_code == 1
    assert "; run `" in result.output
    command = result.output.split("; run `", 1)[1].split("`", 1)[0]
    executable = tmp_path / "bin" / "dsh-tui"
    executable.parent.mkdir()
    executable.write_text(f"#!{sys.executable}\nimport json, os, sys\nassert sys.argv[1:] == ['update']\nprint(json.dumps(dict(os.environ)))\n")
    executable.chmod(0o755)
    captured = subprocess.run(
        ["/bin/sh", "-c", command], env = {**os.environ, "PATH": str(executable.parent)},
        capture_output = True, text = True,
    )
    assert captured.returncode == 0, captured.stderr
    actual = json.loads(captured.stdout)
    expected = {**dsh_agent._get_dsh_tui_env(home), "DSH_HOME": str(home / ".dsh")}
    assert {name: actual[name] for name in expected} == expected
