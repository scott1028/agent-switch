# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE
# Ported from unsloth_cli/tests/test_start.py (unsloth commit 8e11ba15e); see NOTICE.md.

"""Manual install hints, executable resolution and PATH-augmented version probes."""

import io
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_switch import providers, start
from agent_switch.core import (
    install as core_install,
)
from tests.cli_support import _path_aware_which, _simulate_windows
from tests.start_split import set_start_attr


@pytest.mark.parametrize(("agent", "installer"), [
    ("claude", "https://claude.ai/install."),
    ("codex", "@openai/codex"),
    ("opencode", "opencode-ai"),
    ("pi", "@earendil-works/pi-coding-agent"),
    ("omp", "@oh-my-pi/pi-coding-agent"),
    ("dsh", "@deepseek-ai/dsh"),
    ("dsh-tui", "@deepseek-harness-tui/dsh-tui"),
    ("dst", "@deepseek-harness-tui/dsh-tui"),
    ("qwen", "@qwen-code/qwen-code"),
])
@pytest.mark.parametrize("server_args", [(), ("--url", "http://127.0.0.1:1")])
def test_missing_agent_prints_only_manual_install_hint(monkeypatch, capsys, agent, installer, server_args):
    stdin = io.StringIO("y\n")
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    set_start_attr(monkeypatch, "_get_has_terminal", lambda: True)
    monkeypatch.setattr(providers, "detect", lambda *a, **k: pytest.fail("must not probe a server"))
    set_start_attr(monkeypatch, "_connect", lambda *a, **k: pytest.fail("must not connect"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not run an installer"))

    flags = ["--yolo"] if os.name == "nt" and agent in ("dsh-tui", "dst") else []
    with pytest.raises(SystemExit) as exit_status:
        start.start_app([agent, *server_args, *flags], prog_name = "agent-switch")

    assert exit_status.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    [message] = output.err.splitlines()
    executable = "dsh-tui" if agent == "dst" else agent
    assert message.startswith(f"`{executable}` not found on PATH. Install it with: ")
    assert installer in message


@pytest.mark.parametrize("agent", ["dsh-tui", "dst"])
def test_missing_tui_prints_hint_even_without_terminal(monkeypatch, agent):
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    set_start_attr(monkeypatch, "_get_has_terminal", lambda: False)
    flags = ["--yolo"] if os.name == "nt" else []

    result = CliRunner().invoke(start.start_app, [agent, "--provider", "vllm", *flags])

    assert result.exit_code == 1, result.output
    assert "`dsh-tui` not found on PATH" in result.output
    assert "@deepseek-harness-tui/dsh-tui" in result.output


def test_npm_install_hint_uses_user_prefix_on_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    hint = core_install._npm_install_hint("@openai/codex")

    assert shlex.split(hint) == [
        "npm",
        "install",
        "-g",
        "--prefix",
        str(tmp_path / ".local"),
        "@openai/codex",
    ]


@pytest.mark.skipif(os.name == "nt", reason = "POSIX hint form")
def test_npm_install_hint_without_resolvable_home(monkeypatch):
    # A bare container UID has no home; the hint must still build.
    def no_home():
        raise RuntimeError("no home directory")

    monkeypatch.setattr(Path, "home", staticmethod(no_home))

    assert core_install._npm_install_hint("@openai/codex") == "npm install -g @openai/codex"


def test_augment_path_adds_existing_local_bin(monkeypatch, tmp_path):
    # Claude's installer drops its binary in ~/.local/bin but only *suggests* adding it to
    # PATH, so agent-switch appends it in-process to resolve the freshly installed agent.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))  # skip the npm candidate
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    core_install._augment_path_with_install_dirs()
    entries = os.environ["PATH"].split(os.pathsep)
    assert str(local_bin) in entries
    # Appended (lowest precedence), so it never shadows an existing PATH entry.
    assert entries[-1] == str(local_bin)


def test_augment_path_skips_missing_and_duplicate_dirs(monkeypatch, tmp_path):
    # A non-existent ~/.local/bin is not added; an already-present one is not duplicated.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no .local/bin created yet
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))  # skip the npm candidate
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    core_install._augment_path_with_install_dirs()
    assert os.environ["PATH"] == str(tmp_path / "existing")

    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "existing"), str(local_bin)]))
    core_install._augment_path_with_install_dirs()
    assert os.environ["PATH"].split(os.pathsep).count(str(local_bin)) == 1


@pytest.mark.parametrize(("bun_install", "bun_root"), [(None, ".bun"), ("", ".bun"), ("custom", "custom")])
def test_augment_path_adds_bun_global_bin(monkeypatch, tmp_path, bun_install, bun_root):
    # omp's install hint is `bun install -g`, whose shims land in ${BUN_INSTALL:-~/.bun}/bin.
    bun_bin = tmp_path / bun_root / "bin"
    bun_bin.mkdir(parents = True)
    if bun_install is not None:
        monkeypatch.setenv("BUN_INSTALL", str(tmp_path / bun_install) if bun_install else "")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))  # skip the npm candidate
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    core_install._augment_path_with_install_dirs()
    assert os.environ["PATH"].split(os.pathsep)[-1] == str(bun_bin)


def test_augment_path_adds_npm_global_bin_on_windows(monkeypatch, tmp_path):
    # npm -g shims (codex/opencode/pi) land in %APPDATA%\npm on Windows; add it so a freshly
    # installed npm agent resolves even when that dir isn't on PATH yet.
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no ~/.local/bin created
    npm_dir = tmp_path / "Roaming" / "npm"
    npm_dir.mkdir(parents = True)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    core_install._augment_path_with_install_dirs()
    assert str(npm_dir) in os.environ["PATH"].split(os.pathsep)


def test_which_with_install_dirs_finds_agent_and_restores_path(monkeypatch, tmp_path):
    # The probe helper resolves against the augmented PATH but must NOT persist it: only
    # _launch() should mutate PATH for the child process. Here `claude` is only in ~/.local/bin.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))  # skip the npm candidate
    original = str(tmp_path / "existing")
    monkeypatch.setenv("PATH", original)  # local_bin NOT on PATH yet
    monkeypatch.setattr(shutil, "which", _path_aware_which({"claude": local_bin}))
    assert core_install._which_with_install_dirs("claude") == str(local_bin / "claude")
    assert os.environ["PATH"] == original  # restored, no global pollution


def test_augment_path_preserves_defpath_when_path_unset(monkeypatch, tmp_path):
    # PATH unset: shutil.which() and exec*p* fall back to os.defpath (e.g. /bin:/usr/bin), so the
    # augmentation must keep those default dirs instead of collapsing to just the install dir
    # (which would hide a system-installed agent and strip the launched child's normal PATH).
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.delenv("PATH", raising = False)
    core_install._augment_path_with_install_dirs()
    entries = os.environ["PATH"].split(os.pathsep)
    for default_dir in os.defpath.split(os.pathsep):
        if default_dir:
            assert default_dir in entries
    assert str(local_bin) in entries


def test_which_with_install_dirs_keeps_defpath_when_path_unset(monkeypatch, tmp_path):
    # With PATH unset, a system agent on os.defpath (e.g. /usr/bin) must still resolve; the
    # install-dir augmentation must not drop the default search path. PATH is restored to unset.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.delenv("PATH", raising = False)
    sysdir = next(part for part in reversed(os.defpath.split(os.pathsep)) if part)
    monkeypatch.setattr(shutil, "which", _path_aware_which({"claude": Path(sysdir)}))
    assert core_install._which_with_install_dirs("claude") == os.path.join(sysdir, "claude")
    assert "PATH" not in os.environ


def test_prefer_cmd_sibling_is_none_safe_and_posix_noop(monkeypatch, tmp_path):
    assert core_install._prefer_windows_cmd_sibling(None) is None
    # Pin os.name instead of relying on the host: on a Windows runner the rescue
    # would fire and this would assert the opposite of what it means to check.
    monkeypatch.setattr(os, "name", "posix")
    shim = tmp_path / "fake-agent"
    shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    (tmp_path / "fake-agent.cmd").write_text("@ECHO off\n", encoding = "utf-8")
    assert core_install._prefer_windows_cmd_sibling(str(shim)) == str(shim)


def test_which_with_install_dirs_applies_the_cmd_sibling_preference(monkeypatch, tmp_path):
    # The version probes spawn this result directly, bypassing
    # _resolved_launch_command, so the rescue must happen here too.
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake-agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake-agent.cmd"
    cmd.write_text("@ECHO off\n", encoding = "utf-8")
    set_start_attr(monkeypatch, "_get_augmented_path", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda name, path = None: str(posix_shim))

    assert core_install._which_with_install_dirs("fake-agent") == str(cmd)


def test_augment_path_leaves_path_alone_when_nothing_to_add(monkeypatch):
    monkeypatch.setattr(
        Path,
        "home",
        staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no home directory"))),
    )
    monkeypatch.setenv("PATH", "/usr/bin")

    core_install._augment_path_with_install_dirs()

    assert os.environ["PATH"] == "/usr/bin"


def test_probe_env_carries_install_dirs_and_restores_path(monkeypatch, tmp_path):
    # A Node-backed shim whose node sits in an install dir needs that dir on PATH when it runs.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    before = os.environ.get("PATH")

    env = core_install._probe_env(OPENCODE_CONFIG = "/tmp/cfg.json")

    assert str(local_bin) in env["PATH"]
    assert env["OPENCODE_CONFIG"] == "/tmp/cfg.json"
    assert os.environ.get("PATH") == before
