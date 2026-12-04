# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE
# Ported from unsloth_cli/tests/test_start.py (unsloth commit 8e11ba15e); see NOTICE.md.

"""`agent-switch opencode`: config writing, output limits, yolo and subagent wiring."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import agent_switch.start as start
from agent_switch.agents import (
    opencode as opencode_agent,
)
from agent_switch.core import (
    install as core_install,
    options as core_options,
)
from tests.cli_support import (
    BASE,
    KEY,
    MODEL,
    _assert_env_set,
    _assert_windows_agent_copies_injected_skills,
    _capture_launch,
    _launch_command,
    _mcp_registry,
    _opencode_inline_config,
    _path_aware_which,
)
from tests.start_split import set_start_attr


@pytest.mark.parametrize("command_name", ["opencode", "opencode2"])
@pytest.mark.parametrize("is_routed", [False, True])
def test_windows_opencode_copies_injected_skills(fake_vllm, tmp_path, monkeypatch, command_name, is_routed):
    _assert_windows_agent_copies_injected_skills(
        fake_vllm, tmp_path, monkeypatch, "opencode", command_name, is_routed
    )


def _get_skill_snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
            for path in root.rglob("*")}


@pytest.fixture
def opencode_skill_sources(tmp_path, monkeypatch):
    home = tmp_path / "user-home"
    config_home = home / ".config"
    directory = config_home / "opencode"
    for root in [directory / "skills", home / ".claude" / "skills", home / ".agents" / "skills"]:
        (root / "shared").mkdir(parents = True)
        (root / "shared" / "SKILL.md").write_text("---\nname: shared\n---\nUSER\n")
    (directory / "opencode.json").write_text(json.dumps({
        "model": "user-provider/user-model", "skills": {"paths": [str(directory / "skills")]},
        "mcp": {"user-server": {"type": "local", "command": ["true"], "enabled": True}},
    }))
    source = tmp_path / "skill sources" / "shared"
    source.mkdir(parents = True)
    (source / "SKILL.md").write_text("---\nname: shared\n---\nINJECTED\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising = False)
    before_home = _get_skill_snapshot(home)
    before_source = _get_skill_snapshot(source)
    yield source
    assert _get_skill_snapshot(home) == before_home
    assert _get_skill_snapshot(source) == before_source


def test_opencode_native_auto_probes_old_opencode_only_in_install_dir(monkeypatch, tmp_path):
    # Same ordering fix for opencode: an old opencode present only in an install dir is detected
    # so native --auto is not assumed (the old binary rejects it).
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(shutil, "which", _path_aware_which({"opencode": local_bin}))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "1.17.11")
    assert opencode_agent._opencode_supports_native_auto() is False


def test_opencode_command_prefers_installed_v2(monkeypatch):
    set_start_attr(monkeypatch, "_which_with_install_dirs",
        lambda name: "/usr/local/bin/opencode2" if name == "opencode2" else None,
    )
    assert opencode_agent._opencode_command() == ("/usr/local/bin/opencode2", True)


def test_opencode_command_falls_back_to_v1(monkeypatch):
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: None)
    assert opencode_agent._opencode_command() == ("opencode", False)


def test_opencode_command_finds_official_v2_install_dir(monkeypatch, tmp_path):
    install_dir = tmp_path / ".opencode" / "bin"
    install_dir.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(shutil, "which", _path_aware_which({"opencode2": install_dir}))

    assert opencode_agent._opencode_command() == (str(install_dir / "opencode2"), True)


@pytest.mark.parametrize(
    ("version", "expected_v2"),
    [("2.1.4", True), ("opencode 2.0.0", True), ("1.17.12", False), ("development build", False)],
)
def test_opencode_command_detects_v2_installed_as_opencode(monkeypatch, version, expected_v2):
    # Homebrew and the Arch package install OpenCode 2 as plain `opencode`, with no opencode2.
    monkeypatch.setattr(shutil, "which",
        lambda name, path = None: "/usr/local/bin/opencode" if name == "opencode" else None,
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: version)
    assert opencode_agent._opencode_command() == ("opencode", expected_v2)


def test_missing_opencode_subagent_stops_before_connect(monkeypatch):
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: None)
    set_start_attr(monkeypatch, "_connect",
        lambda *a, **k: pytest.fail("missing executable must stop before model connection"),
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--provider", "vllm", "--as-subagent"])

    assert result.exit_code == 1
    assert "`opencode` not found on PATH" in result.output
    assert "opencode-ai" in result.output


def test_opencode_v2_install_hint_names_the_v2_package(monkeypatch):
    hints = []
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))

    def require(name, hint, launch):
        hints.append(hint)
        raise RuntimeError("stop after the install hint")

    set_start_attr(monkeypatch, "_require_agent_for_launch", require)

    result = CliRunner().invoke(start.start_app, ["opencode", "--provider", "vllm"])

    assert result.exit_code == 1
    assert hints[0].endswith("@opencode/cli@latest")


def test_opencode_no_launch_resolves_generation_without_installing(monkeypatch):
    resolved = []
    set_start_attr(monkeypatch, "_which_with_install_dirs",
        lambda name: resolved.append(name)
        or ("/home/me/.opencode/bin/opencode2" if name == "opencode2" else None),
    )
    set_start_attr(monkeypatch, "_connect", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError)
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--provider", "vllm", "--no-launch"])

    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert resolved == ["opencode2"]


def test_launch_native_posix_child_gets_current_pwd(fake_vllm, monkeypatch, tmp_path):
    captured = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", "/stale/outer/repo")
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/opencode")

    def run(command, env):
        captured["command"] = command
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(subprocess, "run", run)

    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE])

    assert result.exit_code == 0, result.output
    assert captured["command"][0] == "/usr/local/bin/opencode"
    if os.name != "nt":
        assert captured["env"]["PWD"] == os.getcwd()


def test_opencode_inline_config_beats_project_config(fake_vllm):
    # A project's opencode.json outranks OPENCODE_CONFIG, so the model pin (and --yolo
    # permissions) ride in OPENCODE_CONFIG_CONTENT, which outranks project config.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--yolo"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert inline["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }
    assert KEY not in result.output  # key stays in the private file, not the env


def test_opencode_inline_config_omits_permission_without_yolo(fake_vllm):
    # A non-yolo session carries no permission inline. OPENCODE_CONFIG_CONTENT outranks the
    # project opencode.json we cannot read, so forcing any value there would override the
    # user's project rules; clearing our own config is the fix, and the inline pins the model.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert "permission" not in inline


def test_opencode_session_temperature_needs_the_capability(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    for argv, capability in ((["--temperature", "0.3"], True), (["--top-k", "40"], None)):
        result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", *argv])
        assert result.exit_code == 0, result.output
        provider = json.loads(config_path.read_text())["provider"][opencode_agent._OPENCODE_PROVIDER]
        assert provider["models"][MODEL["id"]].get("temperature") is capability


@pytest.mark.parametrize(
    ("extra", "session"), [([], "opencode"), (["--as-subagent"], "opencode-subagent")]
)
def test_opencode_v2_omits_the_temperature_capability(extra, session, fake_vllm, tmp_path, monkeypatch):
    # OpenCode 2 reports models.<id>.temperature as an unsupported legacy setting.
    monkeypatch.chdir(tmp_path)
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--temperature", "0.3", *extra]
    )
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / session / "opencode.json"
    provider = json.loads(config_path.read_text())["provider"][opencode_agent._OPENCODE_PROVIDER]
    assert "temperature" not in provider["models"][MODEL["id"]]
    assert provider["options"]["body"]["temperature"] == 0.3


def test_session_carries_the_custom_header_to_the_agent(fake_vllm, tmp_path, monkeypatch):
    # A custom Authorization wins over the API key on agent-switch's own requests too, so the
    # agent config must carry it and drop the apiKey it no longer sends.
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--header", "Authorization=Bearer gateway-token"]
    )
    assert result.exit_code == 0, result.output
    provider = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())["provider"][
        opencode_agent._OPENCODE_PROVIDER
    ]
    assert provider["options"]["headers"] == {"Authorization": "Bearer gateway-token"}
    assert "apiKey" not in provider["options"]


def test_opencode_v1_reads_the_effort_as_reasoning_effort_option(
    fake_vllm, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--reasoning-effort", "low"]
    )
    assert result.exit_code == 0, result.output
    provider = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    provider = provider["provider"][opencode_agent._OPENCODE_PROVIDER]
    assert provider["models"][MODEL["id"]]["options"] == {"reasoningEffort": "low"}
    assert provider["options"]["body"] == {"reasoning_effort": "low"}


# ── OpenClaw (Anthropic /v1/messages) ────────────────────────────────

# ── OpenCode (OpenAI /v1/chat/completions) ───────────────────────────
# Confirmed against OpenCode 1.17.11, 1.18.30, 2.0.3 and 2.0.29: each effort variant sends
# reasoning_effort <name> in the request body, and the empty none first keeps the auxiliary
# title request free of it.
_OPENCODE_EFFORT_VARIANTS = {
    "none": {},
    **{name: {"reasoningEffort": name} for name in ("low", "medium", "high", "xhigh", "max")},
}


def test_opencode_model_entry_gets_the_effort_variants():
    entry = opencode_agent._opencode_model_entry(MODEL)
    assert entry["variants"] == _OPENCODE_EFFORT_VARIANTS
    # The empty none must come first: OpenCode's title request falls back to the first variant.
    assert list(entry["variants"]) == ["none", "low", "medium", "high", "xhigh", "max"]


@pytest.mark.parametrize("v2", [False, True], ids = ["v1", "v2"])
def test_opencode_v1_only_writes_known_image_capabilities(v2):
    provider = opencode_agent._opencode_provider(
        BASE,
        KEY,
        {**MODEL, "supports_image": True},
        v2 = v2,
        served_models = [
            {**MODEL, "supports_image": False},
            {"id": "text", "supports_image": False},
            {"id": "unknown"},
        ],
    )
    capabilities = {
        model_id: {field: model[field] for field in ("attachment", "modalities") if field in model}
        for model_id, model in provider["models"].items()
    }
    expected = {MODEL["id"]: {}, "text": {}, "unknown": {}}
    if not v2:
        expected[MODEL["id"]] = {"attachment": True, "modalities": {"input": ["text", "image"]}}
        expected["text"] = {"attachment": False, "modalities": {"input": ["text"]}}
    assert capabilities == expected


def test_opencode_provider_variants_cover_every_served_model():
    provider = opencode_agent._opencode_provider(
        BASE, "sk-test-abc", MODEL, served_models = [{"id": "other", "context_length": 8192}]
    )
    for model_id in (MODEL["id"], "other"):
        assert provider["models"][model_id]["variants"] == _OPENCODE_EFFORT_VARIANTS


def test_write_opencode_config_fresh(tmp_path):
    path = tmp_path / "opencode.json"
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path)
    config = json.loads(path.read_text())
    provider = config["provider"][opencode_agent._OPENCODE_PROVIDER]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["options"] == {"baseURL": f"{BASE}/v1", "apiKey": "sk-test-abc"}
    # Context limit must be declared, or OpenCode treats it as 0 and disables compaction.
    assert provider["models"] == {
        MODEL["id"]: {
            "name": MODEL["id"],
            "limit": {"context": 131072, "input": 131072, "output": 32_000},
            "variants": _OPENCODE_EFFORT_VARIANTS,
        }
    }
    assert config["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    # Provider filters belong to the launch-time inline overlay, not this config writer.
    assert "disabled_providers" not in config
    # Compaction buffer scaled to ~10% of the window (compact near 90%).
    assert config["compaction"] == {
        "auto": True,
        "reserved": 131072 // 10,
        "preserve_recent_tokens": 26214,  # the --compact-keep default, 131072 * 0.2
    }


def test_write_opencode_config_lists_served_models_and_keeps_resolved_limit(tmp_path):
    path = tmp_path / "opencode.json"
    served_models = [
        {"id": MODEL["id"], "context_length": 250000},
        {"id": "other", "context_length": 8192},
    ]
    opencode_agent.write_opencode_config(
        BASE, "sk-test-abc", MODEL, path, served_models = served_models
    )
    config = json.loads(path.read_text())
    models = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"]
    assert list(models) == [MODEL["id"], "other"]
    assert models[MODEL["id"]]["limit"] == {"context": 131072, "input": 131072, "output": 32_000}
    assert models["other"]["limit"] == {"context": 8192, "input": 8192, "output": 2048}
    assert config["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"


@pytest.mark.parametrize(
    "window, max_tokens, expected",
    [
        (16_384, None, 4_096),
        (32_768, None, 8_192),
        # No longer pinned at 8,192 (#12009).
        (131_072, None, 32_000),
        (143_616, None, 32_000),
        (143_616, 65_536, 65_536),
        (143_616, 200_000, 71_808),
        (32_768, 4_000, 4_000),
    ],
)
def test_opencode_output_limit(window, max_tokens, expected):
    assert core_options.opencode_output_limit(window, max_tokens) == expected


def test_opencode_max_tokens_sets_limit_and_raises_opencode_ceiling(fake_vllm, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "65536"]
    )
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    config = json.loads(config_path.read_text())
    limit = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit == {"context": 131072, "input": 131072, "output": 65536}
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "65536")


def test_opencode_limit_input_keeps_compaction_off_the_output_limit(tmp_path):
    # Without input, OpenCode compacts at context - output and a 65,536 limit compacts at half full.
    path = tmp_path / "opencode.json"
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, max_tokens = 65536)
    config = json.loads(path.read_text())
    limit = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["input"] == limit["context"] == 131072
    assert config["compaction"]["reserved"] == 131072 // 10


@pytest.mark.parametrize(
    "window, expected_reserved, expected_compacts_at",
    [
        (16_384, 4_096, 12_288),
        (32_768, 8_192, 24_576),
        (131_072, 13_107, 117_965),
        (262_144, 26_214, 235_930),
    ],
)
def test_opencode_compaction_reserved(window, expected_reserved, expected_compacts_at):
    reserved = opencode_agent.opencode_compaction_reserved(window, core_options.opencode_output_limit(window))
    assert reserved == expected_reserved
    assert window - reserved == expected_compacts_at


@pytest.mark.parametrize(
    "compact_keep, preserve_recent_tokens",
    [(None, 3_276), (0.3, 4_915)],
)
def test_opencode_subagent_drops_the_compaction_a_normal_session_wrote(
    tmp_path, compact_keep, preserve_recent_tokens
):
    path = tmp_path / "opencode.json"
    small = {**MODEL, "context_length": 16_384}
    opencode_agent.write_opencode_config(
        BASE, "sk-test-abc", small, path, compact_keep = compact_keep
    )
    assert json.loads(path.read_text())["compaction"] == {
        "auto": True,
        "reserved": 4_096,
        "preserve_recent_tokens": preserve_recent_tokens,
    }
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", small, path, as_subagent = True)
    assert "compaction" not in json.loads(path.read_text())


def test_opencode_max_tokens_without_a_window_warns(capsys):
    assert opencode_agent._opencode_output_env({"id": "m"}, 65536) == {}
    assert "--max-tokens is ignored" in capsys.readouterr().err


def test_opencode_max_tokens_under_ceiling_leaves_opencode_env_alone(fake_vllm, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "16000"]
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    limit = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["output"] == 16000
    assert "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX" not in result.output


def test_opencode_max_tokens_raises_a_smaller_inherited_ceiling(fake_vllm, monkeypatch):
    monkeypatch.setenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "8000")
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "16000"]
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "16000")


def test_opencode_max_tokens_recipe_keeps_a_larger_inherited_ceiling(fake_vllm, monkeypatch):
    # The --no-launch recipe must carry the ceiling, or a shell without the export reverts to 32,000.
    monkeypatch.setenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "100000")
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "65536"]
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "100000")


def test_opencode_v2_max_tokens_sets_no_output_env(fake_vllm, tmp_path, monkeypatch):
    # OpenCode 2 never reads the env var; it sends limit.output, up to 256k.
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    monkeypatch.setenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "8000")
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "65536"]
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    limit = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["output"] == 65536
    assert "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX" not in result.output


def test_opencode_max_tokens_past_half_the_window_is_capped(fake_vllm, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--max-tokens", "120000"]
    )
    assert result.exit_code == 0, result.output
    assert "leaves too little" in result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    limit = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["output"] == 131072 // 2


def test_write_opencode_config_preserves_and_idempotent(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(
        json.dumps(
            {
                "theme": "tokyonight",
                "disabled_providers": ["ollama", "agent-switch"],
                "provider": {"anthropic": {"name": "Anthropic"}},
            }
        )
    )
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["theme"] == "tokyonight"
    # The overlay no longer edits disabled_providers; re-enabling agent-switch is done in
    # the inline layer, so an existing list here is preserved untouched.
    assert config["disabled_providers"] == ["ollama", "agent-switch"]
    assert config["provider"]["anthropic"]["name"] == "Anthropic"
    assert config["provider"][opencode_agent._OPENCODE_PROVIDER]["options"]["baseURL"] == f"{BASE}/v1"
    before = path.read_text()
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path)
    assert path.read_text() == before


def test_write_opencode_config_keeps_foreign_disabled_providers(tmp_path):
    # A user who disabled other providers (but not ours) must keep them disabled:
    # the overlay must not rewrite disabled_providers, or those providers get silently
    # re-enabled for the session.
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"disabled_providers": ["openai", "gemini"]}))
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["disabled_providers"] == ["openai", "gemini"]


def test_write_opencode_config_as_subagent_preserves_parent_model(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(
        json.dumps(
            {
                "model": "anthropic/claude-sonnet-4-5",
                "small_model": "anthropic/claude-haiku-4-5",
                "compaction": {"auto": False},
            }
        )
    )
    local = {**MODEL, "id": MODEL["id"] + ":UD-Q4_K_XL"}
    opencode_agent.write_opencode_config(
        BASE,
        "sk-test-abc",
        local,
        path,
        as_subagent = True,
    )
    config = json.loads(path.read_text())
    assert config["model"] == "anthropic/claude-sonnet-4-5"
    assert config["small_model"] == "anthropic/claude-haiku-4-5"
    assert config["compaction"] == {"auto": False}
    agent = config["agent"]["local"]
    assert agent["mode"] == "subagent"
    assert agent["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{local['id']}"
    assert "local agent" in agent["description"].lower()
    assert local["id"] in config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"]


def test_opencode_subagent_inline_keeps_parent_provider_filters(monkeypatch, tmp_path):
    config_path = tmp_path / "opencode.json"
    inherited = {
        "theme": "tokyonight",
        "enabled_providers": ["anthropic"],
    }
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(inherited))
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: "/usr/bin/opencode")
    set_start_attr(monkeypatch, "_wsl_windows_executable", lambda _: None)
    captured = {}

    def run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return SimpleNamespace(
            returncode = 0,
            stdout = json.dumps(
                {
                    "enabled_providers": ["opencode-go"],
                    "disabled_providers": ["ollama", opencode_agent._OPENCODE_PROVIDER],
                    "subagent_depth": 0,
                }
            ),
            stderr = "",
        )

    monkeypatch.setattr(subprocess, "run", run)
    permission = {"edit": "allow"}
    inline = opencode_agent._opencode_subagent_inline_config(config_path, permission)

    assert captured["command"] == ["/usr/bin/opencode", "debug", "config"]
    assert captured["env"]["OPENCODE_CONFIG"] == str(config_path)
    assert inline == {
        "theme": "tokyonight",
        "enabled_providers": [
            "anthropic",
            "opencode-go",
            opencode_agent._OPENCODE_PROVIDER,
        ],
        "disabled_providers": ["ollama"],
        "subagent_depth": 1,
        "permission": permission,
    }


def test_opencode_subagent_inline_preserves_positive_depth(monkeypatch, tmp_path):
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode = 0,
            stdout = json.dumps({"subagent_depth": 3}),
            stderr = "",
        ),
    )

    inline = opencode_agent._opencode_subagent_inline_config(tmp_path / "opencode.json", {})

    assert inline["subagent_depth"] == 3


def test_opencode_subagent_inline_merges_inherited_filters_without_binary(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        json.dumps(
            {
                "enabled_providers": ["opencode-go"],
                "disabled_providers": ["ollama", opencode_agent._OPENCODE_PROVIDER],
            }
        ),
    )
    set_start_attr(monkeypatch, "_which_with_install_dirs", lambda _: None)

    inline = opencode_agent._opencode_subagent_inline_config(tmp_path / "opencode.json", {})

    assert inline["enabled_providers"] == ["opencode-go", opencode_agent._OPENCODE_PROVIDER]
    assert inline["disabled_providers"] == ["ollama"]
    assert inline["subagent_depth"] == 1


def test_opencode_v2_subagent_uses_native_depth_without_debug_probe(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        json.dumps({"enabled_providers": ["anthropic"], "subagent_depth": 2}),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("V2 debug config is not a resolved object"),
    )

    inline = opencode_agent._opencode_subagent_inline_config(
        tmp_path / "opencode.json", {}, command = "opencode2", v2 = True
    )

    assert "subagent_depth" not in inline
    assert inline["enabled_providers"] == ["anthropic", opencode_agent._OPENCODE_PROVIDER]
    assert inline["experimental"] == {"subagent_depth": 2}


def test_opencode_v2_subagent_does_not_override_configured_depth(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising = False)

    inline = opencode_agent._opencode_subagent_inline_config(
        tmp_path / "opencode.json", {}, command = "opencode2", v2 = True
    )

    assert "experimental" not in inline


def test_opencode_inline_scopes_session_to_our_provider(fake_vllm):
    # opencode filters even config-defined providers through enabled/disabled_providers,
    # and a model pin does not bypass that gate. The inline overlay (session-only, highest
    # layer, arrays replace) allowlists our provider and clears the denylist so the local
    # model always loads regardless of the user's config, without reading or editing it.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["enabled_providers"] == [opencode_agent._OPENCODE_PROVIDER]
    assert inline["disabled_providers"] == []
    assert inline["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    # small_model stays on the enabled provider too, so lightweight tasks do not resolve a
    # filtered provider mid-session.
    assert inline["small_model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"


def test_opencode_passthrough_flags_omit_model_flag(fake_vllm):
    # Any passthrough (top-level flags that may precede a subcommand, or a subcommand)
    # is left untouched; --model is not injected. The model is pinned by the inline
    # OPENCODE_CONFIG_CONTENT (highest layer) instead, so it is still forced.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--", "--dir", "repo"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "--dir", "repo"]
    assert "--model" not in command
    assert (
        _opencode_inline_config(result.output)["model"]
        == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    )


def test_opencode_passthrough_subcommand_omits_model_flag(fake_vllm):
    # A passthrough subcommand (e.g. `serve`) takes the model from the pinned config;
    # inserting --model before it would break opencode's arg parsing.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--", "serve"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[0] == "opencode"
    assert command[1] == "serve"
    assert "--model" not in command


def test_connect_opencode_no_launch(fake_vllm, tmp_path):
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "opencode" in result.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    # OPENCODE_CONFIG overlay points at the session file, not the user's global config.
    _assert_env_set(result.output, "OPENCODE_CONFIG", str(config_path))
    inline_config = _opencode_inline_config(result.output)
    config = json.loads(config_path.read_text())
    provider = config["provider"][opencode_agent._OPENCODE_PROVIDER]
    assert provider["options"]["apiKey"] == KEY
    assert config["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    # The session config file (a throwaway overlay, not the user's real config) does not
    # carry provider filters; the session scoping rides in the inline env layer only.
    assert "disabled_providers" not in config
    assert "enabled_providers" not in config
    assert inline_config == {
        "model": f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}",
        "small_model": f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}",
        "enabled_providers": [opencode_agent._OPENCODE_PROVIDER],
        "disabled_providers": [],
    }
    # --no-launch prints an append-safe base command (no --model before a subcommand a
    # driver may append); the model is forced by the inline pin above.
    assert _launch_command(result.output) == ["opencode"]


@pytest.mark.parametrize("as_subagent", [False, True])
def test_connect_opencode_lists_every_served_model(fake_vllm, tmp_path, monkeypatch, as_subagent):
    served_models = [MODEL, {"id": "other", "context_length": 8192}]
    set_start_attr(monkeypatch, "_get_served_models", lambda *args: served_models)
    argv = ["opencode", "--url", BASE, "--no-launch"]
    if as_subagent:
        argv.append("--as-subagent")
    result = CliRunner().invoke(start.start_app, argv)
    assert result.exit_code == 0, result.output
    session = "opencode-subagent" if as_subagent else "opencode"
    config_path = tmp_path / "agents" / session / "opencode.json"
    config = json.loads(config_path.read_text())
    models = config["provider"][opencode_agent._OPENCODE_PROVIDER]["models"]
    assert list(models) == [MODEL["id"], "other"]


def test_connect_opencode_v2_no_launch_uses_private_server(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "--standalone"]
    assert _opencode_inline_config(result.output)["model"] == (
        f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    )
    assert "enabled_providers" not in _opencode_inline_config(result.output)
    assert "disabled_providers" not in _opencode_inline_config(result.output)
    assert f"provider policies must allow '{opencode_agent._OPENCODE_PROVIDER}'" in result.output


def test_connect_opencode_v2_no_launch_uses_resolved_off_path_binary(
    fake_vllm, monkeypatch, tmp_path
):
    binary = tmp_path / ".opencode" / "bin" / "opencode2"
    set_start_attr(monkeypatch, "_opencode_command",
        lambda: (str(binary), True),
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [str(binary), "--standalone"]


def test_connect_opencode_v2_models_uses_private_server(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--", "models"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "models", "--standalone"]


@pytest.mark.parametrize("subcommand", ["upgrade", "update", "uninstall", "reload"])
def test_opencode_v2_registered_subcommands_are_not_tui_paths(subcommand):
    assert opencode_agent._opencode_v2_standalone_args([subcommand]) == [subcommand]
    assert opencode_agent._opencode_native_auto_args([subcommand], True, v2 = True) == (
        [subcommand],
        False,
    )


@pytest.mark.parametrize("subcommand", ["session", "stats"])
def test_opencode_v2_server_subcommands_use_the_private_server(subcommand):
    # They take --standalone (ServerFlags); without it the background service, which lacks the
    # session config, would answer them.
    assert opencode_agent._opencode_v2_standalone_args([subcommand, "x"]) == [
        subcommand,
        "--standalone",
        "x",
    ]
    assert opencode_agent._opencode_native_auto_args([subcommand], True, v2 = True) == (
        [subcommand],
        False,
    )


@pytest.mark.parametrize("path", ["console", "export", "import"])
def test_opencode_v2_unregistered_names_are_tui_paths(path):
    # OpenCode 2 has no top-level console/export/import; export/import moved under `session`.
    assert opencode_agent._opencode_v2_standalone_args([path]) == [path, "--standalone"]
    assert opencode_agent._opencode_native_auto_args([path], True, v2 = True) == (
        [path, "--auto"],
        True,
    )


def test_connect_opencode_as_subagent_preserves_cloud_parent(fake_vllm, tmp_path, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_subagent_inline_config", lambda path, permission, **kwargs: {}
    )
    result = CliRunner().invoke(
        start.start_app,
        [
            "opencode", "--url", BASE,
            "--as-subagent",
            "--no-launch",
            "--model",
            MODEL["id"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode"]
    expected_model = f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    # The agent rides in the inline overlay; nothing else comes from the empty base.
    assert _opencode_inline_config(result.output) == {
        "agent": {
            "local": {
                "description": core_options._SUBAGENT_DESCRIPTION,
                "mode": "subagent",
                "model": expected_model,
                "prompt": core_options._SUBAGENT_INSTRUCTIONS,
            }
        }
    }
    path = tmp_path / "agents" / "opencode-subagent" / "opencode.json"
    config = json.loads(path.read_text())
    assert "model" not in config
    assert "small_model" not in config
    assert "compaction" not in config
    agent = config["agent"]["local"]
    assert agent["model"] == expected_model
    assert "The local model is available as @local and in /models." in result.output


def test_opencode_subagent_installs_binary_before_filter_inspection(fake_vllm, monkeypatch):
    # The effective-config inspection needs the opencode binary; a first launch must
    # offer the install before building the overlay, or a global allowlist read only
    # after _launch installs OpenCode would filter out the new provider.
    installed = {}
    set_start_attr(monkeypatch, "_which_with_install_dirs",
        lambda name: "/usr/local/bin/opencode" if installed.get("done") else None,
    )

    def require(name, hint, launch):
        assert launch is True
        installed["done"] = True
        installed["name"] = name

    set_start_attr(monkeypatch, "_require_agent_for_launch", require)
    inspected = {}

    def inline(path, permission, **kwargs):
        inspected["binary"] = core_install._which_with_install_dirs("opencode")
        return {}

    set_start_attr(monkeypatch, "_opencode_subagent_inline_config", inline)
    set_start_attr(monkeypatch, "_run", lambda *a, **k: None)

    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--as-subagent"])

    assert result.exit_code == 0, result.output
    assert installed["name"] == "opencode"
    assert inspected["binary"] == "/usr/local/bin/opencode"


def test_opencode_subagent_pins_agent_in_inline_overlay(fake_vllm, monkeypatch):
    # A project opencode.json outranks the session file, so the agent must ride in
    # OPENCODE_CONFIG_CONTENT where a repo's own agent.local cannot field-merge over it.
    set_start_attr(monkeypatch, "_opencode_subagent_inline_config", lambda path, permission, **kwargs: {}
    )
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--as-subagent", "--no-launch", "--model", MODEL["id"]],
    )
    assert result.exit_code == 0, result.output
    agent = _opencode_inline_config(result.output)["agent"]["local"]
    assert agent["mode"] == "subagent"
    assert agent["model"] == f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert agent["prompt"] == core_options._SUBAGENT_INSTRUCTIONS
    assert agent["description"] == core_options._SUBAGENT_DESCRIPTION


def test_connect_opencode_subagent_yolo_no_launch_stays_append_safe(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_supports_native_auto", lambda *_: True)
    captured = {}

    def inline(path, permission, **kwargs):
        captured["permission"] = permission
        return {"permission": permission}

    set_start_attr(monkeypatch, "_opencode_subagent_inline_config", inline)
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--as-subagent", "--no-launch", "--yolo"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode"]
    assert "--auto" not in result.output
    assert captured["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "task": "allow",
        "external_directory": {"*": "allow"},
    }
    assert _opencode_inline_config(result.output)["permission"] == captured["permission"]


def test_yolo_opencode_bare_no_launch_uses_permission_fallback(fake_vllm, tmp_path):
    # A bare --no-launch recipe stays append-safe (callers add a subcommand later);
    # `opencode --auto run ...` would select the TUI, not `run`, so keep the config fallback.
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


def test_yolo_opencode_run_uses_native_auto(fake_vllm):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "run", "hello", "--auto"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_v2_run_uses_standalone_and_native_auto(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "run", "hello"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [
        "opencode2",
        "run",
        "--standalone",
        "hello",
        "--auto",
    ]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_v2_mini_uses_permission_fallback(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "mini"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "mini", "--standalone"]
    assert _opencode_inline_config(result.output)["permission"]["edit"] == "allow"


def test_yolo_opencode_tui_resume_uses_native_auto(fake_vllm):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "--session", "sid"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "--session", "sid", "--auto"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_no_yolo_opencode_run_omits_native_auto(fake_vllm):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--no-launch", "--", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", "run", "hello"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_bare_launch_uses_native_auto(fake_vllm, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/opencode")
    set_start_attr(monkeypatch, "_opencode_supports_native_auto", lambda *_: True)
    captured = _capture_launch(monkeypatch, ["opencode", "--url", BASE, "--yolo"])
    assert captured["command"][1:] == [
        "--model",
        f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}",
        "--auto",
    ]
    assert "permission" not in json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])


def test_yolo_opencode_v2_bare_launch_omits_root_model(fake_vllm, monkeypatch):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/opencode2")
    captured = _capture_launch(monkeypatch, ["opencode", "--url", BASE, "--yolo"])

    assert captured["command"][0].endswith("opencode2")
    assert captured["command"][1:] == ["--standalone", "--auto"]
    assert "--model" not in captured["command"]


def test_yolo_opencode_native_auto_clears_prior_config_fallback(fake_vllm, tmp_path):
    fallback = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch"],
    )
    assert fallback.exit_code == 0, fallback.output

    native = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "run", "hello"],
    )
    assert native.exit_code == 0, native.output
    assert _launch_command(native.output) == ["opencode", "run", "hello", "--auto"]
    assert "permission" not in _opencode_inline_config(native.output)
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["permission"] == {
        "edit": "ask",
        "bash": "ask",
        "webfetch": "ask",
        "external_directory": {"*": "ask"},
    }


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.17.11", False),
        ("1.17.12", True),
        ("opencode 1.18.2", True),
        ("development build", False),
    ],
)
def test_opencode_native_auto_version_gate(monkeypatch, version, expected):
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/usr/local/bin/opencode")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: version)
    assert opencode_agent._opencode_supports_native_auto() is expected


def test_opencode_native_auto_assumes_current_without_local_binary(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path = None: None)
    assert opencode_agent._opencode_supports_native_auto() is True


def test_yolo_opencode_old_version_uses_config_fallback(fake_vllm, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/usr/local/bin/opencode")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "1.17.11")
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", "run", "hello"]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


@pytest.mark.parametrize(
    ("args", "expected", "native"),
    [
        ([], ["--auto"], True),
        (["run", "hello"], ["run", "hello", "--auto"], True),
        (
            ["run", "hello", "--", "--literal"],
            ["run", "hello", "--auto", "--", "--literal"],
            True,
        ),
        (["--print-logs", "run", "hello"], ["--print-logs", "run", "hello", "--auto"], True),
        (["--session", "serve"], ["--session", "serve", "--auto"], True),
        (["serve"], ["serve"], False),
        (["--print-logs", "serve"], ["--print-logs", "serve"], False),
        (["run", "--auto", "hello"], ["run", "--auto", "hello"], True),
        # Hidden commands that reject --auto fall back like the visible utility ones.
        (["generate"], ["generate"], False),
        (["console", "login"], ["console", "login"], False),
        # --mini ignores --auto (runMini forces auto=false), so use the config fallback.
        (["--mini"], ["--mini"], False),
        (["--session", "sid", "--mini"], ["--session", "sid", "--mini"], False),
    ],
)
def test_opencode_native_auto_args(args, expected, native):
    assert opencode_agent._opencode_native_auto_args(args, True) == (expected, native)
    assert opencode_agent._opencode_native_auto_args(args, False) == (args, False)


def test_yolo_opencode_non_agent_subcommand_uses_config_fallback(fake_vllm):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", "serve"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "serve"]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


@pytest.mark.parametrize("passthrough", (["generate"], ["console", "login"], ["--mini"]))
def test_yolo_opencode_no_auto_command_uses_config_fallback(fake_vllm, passthrough):
    # generate/console are hidden and reject --auto, --mini ignores it: none get --auto,
    # all keep the config permission fallback.
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--yolo", "--no-launch", "--", *passthrough],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", *passthrough]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


def test_no_yolo_opencode_has_no_permission_block(fake_vllm, tmp_path):
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    # A non-yolo run on a fresh config writes no permission block; it only flips a prior
    # --yolo run's explicit allow back to ask (see the yolo-then-plain test below).
    assert "permission" not in config


def test_no_yolo_opencode_flips_prior_yolo_allow_to_ask(fake_vllm, tmp_path):
    # The core reset: a --yolo run wrote explicit per-tool allow; a later non-yolo run
    # must flip exactly those back to ask so nothing stays auto-approved.
    yolo = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--yolo", "--no-launch"])
    assert yolo.exit_code == 0, yolo.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    assert json.loads(config_path.read_text())["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }
    plain = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(config_path.read_text())["permission"] == {
        "edit": "ask",
        "bash": "ask",
        "webfetch": "ask",
        "external_directory": {"*": "ask"},
    }


def test_write_opencode_config_yolo_unit(tmp_path):
    path = tmp_path / "opencode.json"
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = True)
    config = json.loads(path.read_text())
    assert config["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


def test_no_launch_rerun_clears_stale_opencode_yolo_permissions(fake_vllm, tmp_path):
    # The no-launch config dir is reused across runs, so a --yolo run persists its
    # auto-approve settings; a later run without --yolo must strip them, not leave
    # tool execution silently pre-approved.
    yolo = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--yolo", "--no-launch"])
    assert yolo.exit_code == 0, yolo.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    assert "permission" in json.loads(config_path.read_text())
    plain = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert plain.exit_code == 0, plain.output
    config = json.loads(config_path.read_text())
    # The yolo allow policy is replaced by a prompting one, not deleted (which would
    # revert to OpenCode's permissive "allow" default).
    assert config["permission"] == {
        "edit": "ask",
        "bash": "ask",
        "webfetch": "ask",
        "external_directory": {"*": "ask"},
    }
    # The session provider survives the cleanup.
    assert opencode_agent._OPENCODE_PROVIDER in config["provider"]


def test_write_opencode_config_yolo_then_plain_unit(tmp_path):
    path = tmp_path / "opencode.json"
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = True)
    opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    # A plain rerun replaces the yolo allow policy with a prompting one.
    assert config["permission"] == {
        "edit": "ask",
        "bash": "ask",
        "webfetch": "ask",
        "external_directory": {"*": "ask"},
    }


def test_opencode_non_yolo_flips_only_explicit_allow(tmp_path):
    # Only a tool explicitly set to "allow" (what --yolo writes) is flipped to "ask". A
    # deny/ask a user set is kept, and an absent tool is not added.
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": {"edit": "allow", "bash": "deny", "read": "ask"}}))
    session = opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["permission"] == {"edit": "ask", "bash": "deny", "read": "ask"}
    assert session == {}  # a non-yolo session carries no permission inline


def test_opencode_subagent_non_yolo_clears_yolo_task_permission(tmp_path):
    path = tmp_path / "opencode.json"
    opencode_agent.write_opencode_config(
        BASE,
        "sk-test-abc",
        MODEL,
        path,
        yolo = True,
        as_subagent = True,
    )
    opencode_agent.write_opencode_config(
        BASE,
        "sk-test-abc",
        MODEL,
        path,
        as_subagent = True,
    )

    assert json.loads(path.read_text())["permission"]["task"] == "ask"


def test_opencode_non_yolo_leaves_string_permission(tmp_path):
    # A global string rule ("deny") is a user-managed catch-all; leave it untouched and
    # carry no inline override.
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": "deny"}))
    session = opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"] == "deny"
    assert session == {}


def test_opencode_non_yolo_leaves_catch_all_and_flips_explicit_allow(tmp_path):
    # A "*" catch-all is the user's own rule, never something --yolo writes (yolo sets
    # explicit per-tool allow), so it is left intact; an explicit per-tool "allow" is still
    # flipped to "ask", but an absent tool inheriting the catch-all is not touched.
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": {"*": "allow", "bash": "allow"}}))
    session = opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"] == {"*": "allow", "bash": "ask"}
    assert session == {}


def test_opencode_non_yolo_leaves_granular_object(tmp_path):
    # A granular object value is a user rule (yolo only ever writes a plain "allow" string),
    # so it is left in the file verbatim and never carried inline.
    path = tmp_path / "opencode.json"
    obj = {"read *": "deny", "git *": "ask"}
    path.write_text(json.dumps({"permission": {"bash": dict(obj)}}))
    session = opencode_agent.write_opencode_config(BASE, "sk-test-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"]["bash"] == obj
    assert session == {}


def test_resume_opencode_config_in_stable_dir(fake_vllm, tmp_path, monkeypatch):
    # opencode's session data lives in ~/.local/share/opencode (never relocated), so
    # resume already survives exit; --persist also stabilizes its config overlay dir.
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/opencode")
    captured = _capture_launch(monkeypatch, ["opencode", "--url", BASE, "--persist"])
    stable = tmp_path / "agents" / "opencode"
    assert captured["env"]["OPENCODE_CONFIG"] == str(stable / "opencode.json")
    assert stable.exists()


def test_persist_bare_opencode_launch_has_no_resume_token(fake_vllm, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/opencode")
    captured = _capture_launch(monkeypatch, ["opencode", "--url", BASE, "--persist"])
    assert "--continue" not in captured["command"]
    assert captured["command"][1:] == ["--model", f"{opencode_agent._OPENCODE_PROVIDER}/{MODEL['id']}"]


# ── --mcp / --mcp-all: session-only MCP mounting ─────────────────────


def _opencode_user_global_mcp(tmp_path, monkeypatch) -> dict:
    # A global server the session does not mount must be copied and disabled, not deleted.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    entry = {"type": "remote", "url": "http://127.0.0.1:9/mcp", "enabled": True}
    (global_dir / "opencode.json").write_text(json.dumps({"mcp": {"user-server": entry}}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    return entry


def test_connect_opencode_mcp_writes_local_and_remote_entries(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    user_entry = _opencode_user_global_mcp(tmp_path, monkeypatch)
    _mcp_registry()
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7", "--mcp", "github"]
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["context7"] == {
        "type": "local",
        "command": ["npx", "-y", "@upstash/context7-mcp"],
        "environment": {},
        "enabled": True,
    }
    assert config["mcp"]["github"] == {
        "type": "remote",
        "url": "https://api.githubcopilot.com/mcp/",
        "headers": {"Authorization": "Bearer gh-secret"},
        "enabled": True,
    }
    # The unmounted global entry is a full copy with enabled: false (a partial entry can fail
    # the per-layer schema check).
    assert config["mcp"]["user-server"] == {**user_entry, "enabled": False}
    assert "gh-secret" not in result.output


def test_connect_opencode_mcp_all_mounts_every_registry_server(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    _opencode_user_global_mcp(tmp_path, monkeypatch)
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp-all"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert {name for name, entry in config["mcp"].items() if entry["enabled"]} == {
        "context7",
        "github",
    }


def test_connect_opencode_mcp_url_mounts_without_a_registry(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-empty"))
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp-url", "ev:http://127.0.0.1:18331/mcp"]
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["ev"] == {
        "type": "remote",
        "url": "http://127.0.0.1:18331/mcp",
        "headers": {},
        "enabled": True,
    }


def test_connect_opencode_mcp_stdio_mounts_without_a_registry(fake_vllm, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-empty"))
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--no-launch", "--mcp-stdio", "ev:npx -y @modelcontextprotocol/server-everything@2026.8.31"],
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["ev"] == {
        "type": "local",
        "command": ["npx", "-y", "@modelcontextprotocol/server-everything@2026.8.31"],
        "environment": {},
        "enabled": True,
    }


def test_connect_opencode_mcp_stdio_shell_form(fake_vllm, tmp_path, monkeypatch):
    # fake_vllm stubs shutil.which to None; the shell form needs bash found.
    monkeypatch.setattr(shutil, "which", lambda name, path = None: "/bin/bash" if name == "bash" else None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-empty"))
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--no-launch", "--mcp-stdio", 'ev="npx -y @modelcontextprotocol/server-everything@2026.8.31"'],
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["ev"] == {
        "type": "local",
        "command": ["bash", "-lc", "exec npx -y @modelcontextprotocol/server-everything@2026.8.31"],
        "environment": {},
        "enabled": True,
    }


def test_connect_opencode_without_mcp_flags_has_no_mcp_key(fake_vllm, tmp_path, monkeypatch):
    _opencode_user_global_mcp(tmp_path, monkeypatch)
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert "mcp" not in config


def test_opencode_mcp_state_cleared_on_rerun_without_flags(fake_vllm, tmp_path, monkeypatch):
    # A --no-launch session config is reused, so the next run must not keep the earlier mount.
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    assert "mcp" in json.loads(config_path.read_text())
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "mcp" not in json.loads(config_path.read_text())


def test_opencode_unparseable_global_config_warns_and_continues(fake_vllm, tmp_path, monkeypatch, capsys):
    # Still unparseable after the JSONC handling: warn, keep its servers.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "opencode.json").write_text("{ this is not json")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    assert "couldn't parse" in result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert list(config["mcp"]) == ["context7"]


def test_opencode_commented_jsonc_global_mcp_is_disabled(fake_vllm, tmp_path, monkeypatch):
    # .jsonc with comments is OpenCode's documented format: parse it and disable its unmounted servers.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "opencode.jsonc").write_text(
        "{\n  // the user's own server\n  \"mcp\": {\"user-server\": {\"type\": \"remote\", "
        "\"url\": \"http://127.0.0.1:9/mcp\", /* block */ \"enabled\": true}},\n}\n"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["user-server"] == {
        "type": "remote",
        "url": "http://127.0.0.1:9/mcp",
        "enabled": False,
    }


def test_opencode_global_mcp_from_two_files_both_disabled(fake_vllm, tmp_path, monkeypatch):
    # OpenCode loads config.json, opencode.json and opencode.jsonc; every unmounted name is disabled.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "config.json").write_text(
        json.dumps({"mcp": {"old-server": {"type": "local", "command": ["true"]}}})
    )
    (global_dir / "opencode.jsonc").write_text(
        json.dumps({"mcp": {"new-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp"}}})
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["old-server"] == {"type": "local", "command": ["true"], "enabled": False}
    assert config["mcp"]["new-server"] == {
        "type": "remote",
        "url": "http://127.0.0.1:9/mcp",
        "enabled": False,
    }


def test_opencode_v2_disables_native_global_mcp_servers(fake_vllm, tmp_path, monkeypatch):
    # OpenCode 2 keeps servers under mcp.servers (off with disabled: true) and takes its global
    # dir from OPENCODE_CONFIG_DIR first; a later document replaces a server whole.
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    global_dir = tmp_path / "custom-config"
    global_dir.mkdir()
    (global_dir / "opencode.json").write_text(json.dumps({"mcp": {
        "timeout": {"startup": 5000},
        "servers": {
            "native-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp"},
            "context7": {"type": "remote", "url": "http://127.0.0.1:9/other"},
        },
        "legacy-server": {"type": "local", "command": ["true"]},
    }}))
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(global_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["servers"] == {
        "native-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp", "disabled": True},
    }
    assert config["mcp"]["legacy-server"] == {"type": "local", "command": ["true"], "enabled": False}
    assert config["mcp"]["context7"]["enabled"] is True
    assert "timeout" not in config["mcp"]


@pytest.mark.parametrize("v2", [True, False])
def test_opencode_v2_refuses_a_mounted_server_named_servers(v2, fake_vllm, tmp_path, monkeypatch):
    # OpenCode 2 reads an untyped mcp.servers as its native map, which our overlay may need.
    set_start_attr(monkeypatch, "_opencode_command",
        lambda *_: ("opencode2", True) if v2 else ("opencode", False),
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--url", BASE, "--no-launch", "--mcp-url", "servers:http://127.0.0.1:9/mcp"],
    )
    if v2:
        assert result.exit_code == 1, result.output
        assert "servers" in result.output and "another name" in result.output
    else:
        assert result.exit_code == 0, result.output


def test_opencode_v2_global_server_named_servers_stays_on_with_a_warning(
    fake_vllm, tmp_path, monkeypatch
):
    # A typed global server named servers and the native map cannot share one overlay document.
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "opencode.json").write_text(
        json.dumps({"mcp": {"servers": {"type": "local", "command": ["true"]}}})
    )
    (global_dir / "opencode.jsonc").write_text(json.dumps({"mcp": {
        "servers": {"native-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp"}},
    }}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["servers"] == {
        "native-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp", "disabled": True},
    }
    assert "named 'servers' stays enabled" in result.output


def test_opencode_v2_ignores_the_1x_config_json(fake_vllm, tmp_path, monkeypatch):
    # OpenCode 2 loads only opencode.json and opencode.jsonc from its global dir.
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "config.json").write_text(
        json.dumps({"mcp": {"old-server": {"type": "local", "command": ["true"]}}})
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert list(config["mcp"]) == ["context7"]


def test_opencode_v1_writes_no_native_mcp_servers(fake_vllm, tmp_path, monkeypatch):
    # OpenCode 1 has no mcp.servers map, so a V2-shaped global config adds no "servers" entry.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "opencode.json").write_text(json.dumps({"mcp": {
        "servers": {"native-server": {"type": "remote", "url": "http://127.0.0.1:9/mcp"}},
    }}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert list(config["mcp"]) == ["context7"]


def test_opencode_jsonc_comment_marker_in_string_survives(fake_vllm, tmp_path, monkeypatch):
    # Comment markers inside a string value must not be stripped as comments.
    global_dir = tmp_path / "xdg" / "opencode"
    global_dir.mkdir(parents = True)
    (global_dir / "opencode.jsonc").write_text(
        '{"mcp": {"odd-server": {"type": "remote", "url": "http://x//y/*z*/mcp"}}} // trailing'
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    _mcp_registry()
    result = CliRunner().invoke(start.start_app, ["opencode", "--url", BASE, "--no-launch", "--mcp", "context7"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["mcp"]["odd-server"] == {
        "type": "remote",
        "url": "http://x//y/*z*/mcp",
        "enabled": False,
    }


def test_opencode_mcp_with_as_subagent_fails(fake_vllm):
    _mcp_registry()
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--url", BASE, "--as-subagent", "--no-launch", "--mcp", "context7"]
    )
    assert result.exit_code == 1
    assert "--mcp/--mcp-all/--mcp-url/--mcp-oauth-url/--mcp-header/--mcp-stdio/--mcp-env cannot be combined with --as-subagent" in result.output


# ── Native launch (no --url/--provider) ──────────────────────────────


def _native_no_connect(monkeypatch):
    set_start_attr(monkeypatch, "_connect",
        lambda *args, **kwargs: pytest.fail("native launch must not connect"),
    )


def test_native_opencode_bare_sets_no_config(fake_vllm, monkeypatch):
    _native_no_connect(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode"]
    assert "OPENCODE_CONFIG" not in result.output


def test_native_opencode_config_holds_only_mcp(fake_vllm, tmp_path, monkeypatch):
    _native_no_connect(monkeypatch)
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--mcp-stdio", "ev:npx everything"]
    )
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / "opencode-native" / "opencode.json"
    _assert_env_set(result.output, "OPENCODE_CONFIG", str(config_path))
    config = json.loads(config_path.read_text())
    assert set(config) == {"$schema", "mcp"}
    assert config["mcp"] == {
        "ev": {"type": "local", "command": ["npx", "everything"], "environment": {}, "enabled": True}
    }


def test_native_opencode_yolo_routes_to_auto(fake_vllm, monkeypatch):
    _native_no_connect(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "--yolo"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", "--auto"]


@pytest.mark.parametrize(
    "flag",
    [
        ["--model", "org/model"],
        ["--max-tokens", "4096"],
        ["--top-p", "0.9"],
        ["--no-model-load"],
        ["--as-subagent"],
        ["--persist"],
    ],
)
def test_native_opencode_refuses_local_only_flags(fake_vllm, monkeypatch, flag):
    _native_no_connect(monkeypatch)
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", *flag])
    assert result.exit_code == 1
    assert "needs --url or --provider" in result.output


@pytest.mark.parametrize("is_v2", [False, True])
@pytest.mark.parametrize("has_mcp", [False, True])
def test_native_opencode_skill_config_mounts_and_clears(fake_vllm, tmp_path, monkeypatch, opencode_skill_sources, is_v2, has_mcp):
    source = opencode_skill_sources
    _native_no_connect(monkeypatch)
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2" if is_v2 else "opencode", is_v2))
    args = ["opencode", "--no-launch"]
    baseline = CliRunner().invoke(start.start_app, args)
    assert baseline.exit_code == 0, baseline.output
    assert "OPENCODE_CONFIG" not in baseline.output
    cfg = tmp_path / "agents" / "opencode-native"
    assert not (cfg / "skills").exists()
    result = CliRunner().invoke(start.start_app, [
        *args, "--skill", str(source), "--skill", f"renamed:{source}",
        *(["--mcp-stdio", "ev:npx everything"] if has_mcp else []),
    ])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCODE_CONFIG", str(cfg / "opencode.json"))
    config = json.loads((cfg / "opencode.json").read_text())
    assert set(config) == {"$schema", "skills", *(["mcp"] if has_mcp else [])}
    assert config["skills"] == {"paths": [str(cfg / "skills")]}
    if has_mcp:
        assert config["mcp"]["ev"]["command"] == ["npx", "everything"]
    assert (cfg / "skills" / "shared").resolve() == source
    assert (cfg / "skills" / "shared").is_symlink()
    assert not (cfg / "skills" / "renamed").is_symlink()
    assert "name: renamed\n" in (cfg / "skills" / "renamed" / "SKILL.md").read_text()
    assert _launch_command(result.output) == _launch_command(baseline.output)
    cleared = CliRunner().invoke(start.start_app, args)
    assert cleared.exit_code == 0, cleared.output
    assert "OPENCODE_CONFIG" not in cleared.output
    assert not (cfg / "opencode.json").exists()
    assert not os.path.lexists(cfg / "skills" / "shared")
    assert not (cfg / "skills" / "renamed").exists()


def test_native_opencode_skill_set_injects_nested_skills(fake_vllm, tmp_path, monkeypatch, opencode_skill_sources):
    _native_no_connect(monkeypatch)
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode", False))
    set_root = tmp_path / "set"
    alpha = set_root / "group" / "alpha"
    alpha.mkdir(parents = True)
    (alpha / "SKILL.md").write_text("Nested.\n")
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "--skill-set", str(set_root)])
    assert result.exit_code == 0, result.output
    cfg = tmp_path / "agents" / "opencode-native"
    assert (cfg / "skills" / "alpha").is_symlink()
    assert (cfg / "skills" / "alpha").resolve() == alpha


@pytest.mark.parametrize("is_v2", [False, True])
@pytest.mark.parametrize("should_persist", [False, True])
def test_routed_opencode_skills_clear_on_rerun(fake_vllm, tmp_path, monkeypatch, opencode_skill_sources, is_v2, should_persist):
    source = opencode_skill_sources
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2" if is_v2 else "opencode", is_v2))
    args = ["opencode", "--url", BASE, "--no-launch", *(["--persist"] if should_persist else [])]
    result = CliRunner().invoke(start.start_app, [*args, "--skill", str(source), "--skill", f"renamed:{source}"])
    assert result.exit_code == 0, result.output
    cfg = tmp_path / "agents" / "opencode"
    config_path = cfg / "opencode.json"
    config = json.loads(config_path.read_text())
    assert config["skills"] == {"paths": [str(cfg / "skills")]}
    assert (cfg / "skills" / "shared").is_symlink()
    assert (cfg / "skills" / "shared").resolve() == source
    assert not (cfg / "skills" / "renamed").is_symlink()
    assert "name: renamed\n" in (cfg / "skills" / "renamed" / "SKILL.md").read_text()
    cleared = CliRunner().invoke(start.start_app, args)
    assert cleared.exit_code == 0, cleared.output
    assert "skills" not in json.loads(config_path.read_text())
    assert not os.path.lexists(cfg / "skills" / "shared")
    assert not (cfg / "skills" / "renamed").exists()
    assert _launch_command(cleared.output) == _launch_command(result.output)


def test_native_opencode_alias_carries_skill_config(fake_vllm, tmp_path, monkeypatch, opencode_skill_sources):
    _native_no_connect(monkeypatch)
    set_start_attr(monkeypatch, "_check_alias", lambda alias: None)
    result = CliRunner().invoke(start.start_app, [
        "opencode-personal", "--no-launch", "--skill", str(opencode_skill_sources), "--", "run", "hello",
    ])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [
        "bash", "-ic", 'opencode-personal "$@"', "agent-switch", "run", "hello",
    ]
    cfg = tmp_path / "agents" / "opencode-native"
    _assert_env_set(result.output, "OPENCODE_CONFIG", str(cfg / "opencode.json"))
    assert json.loads((cfg / "opencode.json").read_text())["skills"] == {"paths": [str(cfg / "skills")]}


@pytest.mark.parametrize("is_routed", [False, True])
def test_opencode_skill_refuses_subagent_before_connect(fake_vllm, monkeypatch, opencode_skill_sources, is_routed):
    _native_no_connect(monkeypatch)
    result = CliRunner().invoke(start.start_app, [
        "opencode", *(["--url", BASE] if is_routed else []), "--as-subagent", "--no-launch",
        "--skill", str(opencode_skill_sources),
    ])
    assert result.exit_code == 1
    assert "--skill cannot be combined with --as-subagent." in result.output
    assert fake_vllm == []


@pytest.mark.parametrize("is_routed", [False, True])
def test_opencode_skill_paths_use_selected_command_for_translation(fake_vllm, tmp_path, monkeypatch, opencode_skill_sources, is_routed):
    set_start_attr(monkeypatch, "_opencode_command", lambda *_: ("opencode2", True))
    calls = []
    translated = r"C:\Users\test user\session\skills"

    def translate(path, command):
        calls.append((path, command))
        return translated

    monkeypatch.setattr(opencode_agent, "_agent_config_path", translate)
    result = CliRunner().invoke(start.start_app, [
        "opencode", *(["--url", BASE] if is_routed else []), "--no-launch", "--skill", str(opencode_skill_sources),
    ])
    assert result.exit_code == 0, result.output
    cfg = tmp_path / "agents" / ("opencode" if is_routed else "opencode-native")
    assert json.loads((cfg / "opencode.json").read_text())["skills"] == {"paths": [translated]}
    assert calls == [(cfg / "skills", ["opencode2"])]
