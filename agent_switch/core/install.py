# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE

"""PATH augmentation, agent resolution with install dirs, and version probes."""

import contextlib
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from agent_switch._coding_agents import (
    deepseek_harness_executables_on_path,
    is_deepseek_harness_executable,
)
from agent_switch.core.options import _fail
from agent_switch.core.platform import _powershell_quote


def _npm_install_hint(package: str, *, ignore_scripts: bool = False) -> str:
    parts = ["npm", "install", "-g"]
    if os.name != "nt":
        # No home (bare container UID): fall back to npm's own prefix instead of failing.
        try:
            parts.extend(("--prefix", str(Path.home() / ".local")))
        except (RuntimeError, OSError):
            pass
    if ignore_scripts:
        parts.append("--ignore-scripts")
    parts.append(package)
    if os.name == "nt":
        return " ".join(_powershell_quote(part) for part in parts)
    return shlex.join(parts)


def _codex_executable_version(executable: str) -> Optional[tuple[int, int, int]]:
    try:
        output = subprocess.check_output(
            [executable, "--version"],
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            stderr = subprocess.DEVNULL,
            env = _probe_env(),
        )
    except Exception:
        return None
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
    return tuple(int(part) for part in match.groups()) if match else None


def _agent_version_at_least(command: str, minimum: tuple) -> bool:
    executable = _which_with_install_dirs(command)
    if executable is None:
        # Only --no-launch gets here without the agent; its recipe may run elsewhere.
        return True
    version = _codex_executable_version(executable)
    return version is not None and version >= minimum


def _get_augmented_path() -> Optional[str]:
    """The PATH with known install dirs appended, or None when PATH is unset and nothing is added, so callers keep the shutil.which os.defpath fallback."""
    # Add known install dirs so a freshly installed agent resolves without a new shell. User dirs are appended, so existing tools keep precedence; a missing home (bare container UID) just means there are none.
    try:
        home = Path.home()
    except (RuntimeError, OSError):
        home = None
    candidates = [home / ".local" / "bin", home / ".opencode" / "bin"] if home is not None else []
    # `bun install -g` (omp) puts shims in ${BUN_INSTALL:-$HOME/.bun}/bin
    # (oh-my-pi scripts/link-omp.sh:26).
    bun_install = os.environ.get("BUN_INSTALL") or (home / ".bun" if home is not None else None)
    if bun_install:
        candidates.append(Path(bun_install) / "bin")
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "npm")
    current = os.environ.get("PATH")
    unset = current is None
    if unset:
        # PATH unset: shutil.which() and exec*p* fall back to os.defpath (/bin:/usr/bin), so keep that default instead of collapsing to just the install dirs, which would hide a system-installed agent and strip the launched child's normal PATH. An explicitly empty PATH is left as-is: like shutil.which, it means "search nothing", not os.defpath.
        current = os.defpath
    seen = {os.path.normcase(entry) for entry in current.split(os.pathsep) if entry}
    additions = [
        str(directory)
        for directory in candidates
        if directory.is_dir() and os.path.normcase(str(directory)) not in seen
    ]
    if not additions:
        return None if unset else current
    return os.pathsep.join(part for part in (current, *additions) if part)


def _augment_path_with_install_dirs() -> None:
    # Persist the augmented PATH in os.environ so a launched child inherits it; probes resolve against _get_augmented_path() instead of mutating PATH.
    augmented = _get_augmented_path()
    if augmented is not None:
        os.environ["PATH"] = augmented


def _probe_env(**extra: str) -> dict:
    """Environment for probes that RUN a resolved shim. The copy carries the augmented PATH, so a Node-backed shim whose node sits in an install dir finds it when executed."""
    env = os.environ.copy()
    augmented = _get_augmented_path()
    if augmented is not None:
        env["PATH"] = augmented
    env.update(extra)
    return env


def _prefer_windows_cmd_sibling(executable: Optional[str]) -> Optional[str]:
    """Prefer the sibling .cmd when Windows resolved an extensionless npm/pnpm shim. cmd-shim writes ``to``, ``to.cmd`` and ``to.ps1``, and shutil.which can return the extensionless POSIX shim, which CreateProcess rejects with WinError 193. Measured on windows-latest: 3.12.0 probes the bare name before PATHEXT (gh-109590) and 3.12.1 onwards do not, and a PATHEXT holding "." reaches the same place on any version. Substituted only when the file opens with a shebang, so a real PE keeps priority over a stale wrapper beside it; matched on not-a-Windows-suffix so a dotted bin name is caught too."""
    if executable is None or os.name != "nt":
        return executable
    if Path(executable).suffix.lower() in {".exe", ".com", ".cmd", ".bat", ".ps1"}:
        return executable
    with contextlib.suppress(OSError):
        with open(executable, "rb") as resolved_file:
            if resolved_file.read(2) == b"#!":
                # .CMD only matters on case-sensitive volumes; no writer emits .bat.
                for extension in (".cmd", ".CMD"):
                    sibling = Path(executable + extension)
                    if sibling.is_file():
                        return str(sibling)
    return executable


def _which_with_install_dirs(name: str) -> Optional[str]:
    # shutil.which(name), but searching the known agent install dirs too, so a version probe resolves the same binary _launch() will (it augments PATH before it runs). Without this an agent present only in ~/.local/bin / %APPDATA%
    # pm is missed, wrongly assumed current, and launched with flags an older build rejects. The augmented PATH is passed to shutil.which, never written to os.environ: only _launch() should persist the augmentation for the child process.
    # Callers spawn this result directly, so the shim rescue is needed here too, not only in _resolved_launch_command.
    return _prefer_windows_cmd_sibling(shutil.which(name, path = _get_augmented_path()))


def _which_deepseek_harness_with_install_dirs() -> Optional[str]:
    """Find the first valid DeepSeek Harness even when another ``dsh`` shadows it."""
    for executable in deepseek_harness_executables_on_path(_get_augmented_path()):
        executable = _prefer_windows_cmd_sibling(executable)
        if executable is not None and is_deepseek_harness_executable(executable):
            return executable
    return None


def _resolve_agent(name: str, install_hint: str, resolver) -> str:
    executable = resolver(name)
    if name == "dsh":
        if executable is not None and is_deepseek_harness_executable(executable):
            return executable
        harness = _which_deepseek_harness_with_install_dirs()
        if harness is not None:
            return harness
        if executable is not None:
            _fail(
                f"`{executable}` is not DeepSeek Harness. Install DeepSeek Harness "
                f"with: {install_hint}"
            )
    elif executable is not None:
        return executable
    _fail(f"`{name}` not found on PATH. Install it with: {install_hint}")


def _require_agent_for_launch(name: str, install_hint: str, launch: bool) -> Optional[str]:
    if not launch:
        return None
    return _resolve_agent(name, install_hint, _which_with_install_dirs)
