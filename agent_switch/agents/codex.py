# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE

"""`agent-switch codex`: Codex config/catalog writers, overlays and subagent bridge."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Literal, Optional

import typer

from agent_switch.core.install import (
    _agent_version_at_least,
    _codex_executable_version,
    _npm_install_hint,
    _require_agent_for_launch,
    _which_with_install_dirs,
)
from agent_switch.core.launch import (
    _ALIAS_META,
    _agent_command,
    _check_alias,
    _connect,
    _get_served_models,
    _resolve_target,
    _run,
    _run_native,
)
from agent_switch.core.mcp import load_mcp_servers
from agent_switch.core.overlay import (
    _link_overlay_entry,
    link_user_store,
    remove_native_overlay,
    write_native_overlay,
)
from agent_switch.core.options import (
    LoadOptions,
    ProviderName,
    ServerOptions,
    _AS_SUBAGENT_OPTION,
    _COMPACT_AT_OPTION,
    _CONTEXT_OPTION,
    _HEADER_OPTION,
    _KEY_OPTION,
    _LAUNCH_OPTION,
    _MCP_ALL_OPTION,
    _MCP_ENV_OPTION,
    _MCP_HEADER_OPTION,
    _MCP_OAUTH_URL_OPTION,
    _MCP_OPTION,
    _MCP_STDIO_OPTION,
    _MCP_URL_OPTION,
    _MIN_P_OPTION,
    _MODEL_LOAD_OPTION,
    _MODEL_OPTION,
    _PANEL_SESSION,
    _PRESENCE_PENALTY_OPTION,
    _PROVIDER_OPTION,
    _REASONING_EFFORT_OPTION,
    _REASONING_FIELDS,
    _REASONING_OPTION,
    _REPETITION_PENALTY_OPTION,
    _SKILL_OPTION,
    _SKILL_SET_OPTION,
    _SUBAGENT_DESCRIPTION,
    _TEMPERATURE_OPTION,
    _TOP_K_OPTION,
    _TOP_P_OPTION,
    _URL_OPTION,
    _VERBOSE_OPTION,
    _YOLO_OPTION,
    _drop_overridden_args,
    _echo_verbose,
    _fail,
    _refuse_local_only,
    _yolo_command_flags,
)
from agent_switch.core.platform import (
    _is_junction,
    _looks_like_path,
    _remove_overlay_entry,
    _wsl_windows_executable,
)
from agent_switch.core.session import _agent_config_path, _session_config
from agent_switch.core.skills import load_skills, write_skills
from agent_switch.core.storage import _write_private_json, _write_private_text
from agent_switch.providers.utils import get_has_custom_authorization


_CODEX_PROFILE = "agent_switch"


_CODEX_ENV_KEY = "AGENT_SWITCH_AUTH_TOKEN"


# Codex treats an SSE stream with no bytes for this long as lost, cancels it and reconnects. Its default is 300000 (5 minutes), measured against the WHOLE quiet period, and a local server may send nothing at all while it processes the prompt. A local CPU host chews through a prompt at low tens of tokens a second and Codex's own preamble is several thousand tokens before the user has typed anything: 16.1 tok/s measured on a 2-core box means ~460s of silence for a ~7300-token first turn, so the default trips before the first token exists. The reconnect is worse than the wait, because the server hands the retry a different parallel slot whose KV cache shares no prefix, so each attempt restarts prompt processing from zero and the five retries can never converge. Observed as a request completing in exactly 300056ms with `Reconnecting... 1/5` and no turn ever finishing. 20 minutes here, sized to be longer than a slow local first turn rather than to any server-side budget: nothing here bounds generation, and a genuinely dead stream is still caught, just later.
_CODEX_STREAM_IDLE_TIMEOUT_MS = 1_200_000


# Codex clamps auto_compact_token_limit to 90% of the window (codex-rs protocol/src/openai_models.rs auto_compact_token_limit).
_CODEX_COMPACT_CEILING = 0.9


_CODEX_SUBAGENT_MCP_MODULE = "agent_switch.codex_subagent_mcp"


_CODEX_SUBAGENT_MCP_SERVER = "local_agent"


_CODEX_SUBAGENT_MCP_TOOL = "spawn_local_agent"


_CODEX_SUBAGENT_CONFIG_ENV = "AGENT_SWITCH_CODEX_SUBAGENT_CONFIG"


_CODEX_PARENT_OVERLAY_MANIFEST = ".agent-switch-parent-overlay.json"


# The user's own thread history in their CODEX_HOME, which every session links instead of keeping
# its own: rollouts (references/codex/codex-rs/rollout/src/lib.rs:86-87), the writer locks
# (rollout/src/writer_lock.rs:17), the thread name index (rollout/src/session_index.rs:20) and
# the prompt history (message-history/src/lib.rs:52). The SQLite state is never linked; it
# follows CODEX_SQLITE_HOME instead.
_CODEX_USER_SESSION_DIRS = ("sessions", "archived_sessions", "thread-writer-locks")
_CODEX_USER_SESSION_FILES = ("session_index.jsonl", "history.jsonl")


# codex records each thread's rollout path through CODEX_HOME
# (references/codex/codex-rs/rollout/src/recorder.rs:1770-1791) and never rewrites a recorded
# one (rollout/src/state_db.rs:563-567,622-627), so a session that shares your history keeps its
# home between runs; --no-persist is a throwaway that shares nothing.
_CODEX_PERSIST_OPTION = typer.Option(
    None,
    "--persist/--no-persist",
    rich_help_panel = _PANEL_SESSION,
    help = "Keep the session dir and share your codex history (on by default; --no-persist: "
    "throwaway and isolated).",
)


_CODEX_WSL_HISTORY_NOTE = (
    "Note: codex runs as a Windows program, which can't follow links into WSL, so this session "
    "keeps its own history instead of sharing yours."
)


_CODEX_SUBAGENT_TOOL_DESCRIPTION = (
    f"{_SUBAGENT_DESCRIPTION} Use this tool instead of the built-in spawn_agent tool for those "
    "requests. Other subagent requests may use the built-in tools normally."
)


_CODEX_SUBAGENT_ROUTING_INSTRUCTIONS = (
    "When the user asks to spawn a local agent, you must call the "
    "spawn_local_agent MCP tool once with the complete task. Do not answer, simulate the "
    "result, call wait, or use a built-in subagent before calling the tool. Use built-in "
    "subagents for other delegation requests."
)


_PROVIDER_HEADER = f"[model_providers.{_CODEX_PROFILE}]"


_CODEX_ENV_UNSET = ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN")


_CODEX_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _codex_reasoning_effort(
    reasoning: Optional[str], reasoning_effort: Optional[str]
) -> Optional[str]:
    if reasoning == "off":
        return "none"
    if reasoning_effort in _CODEX_REASONING_EFFORTS:
        return reasoning_effort
    return None


def _codex_provider_table(base: str, headers: Optional[dict] = None) -> str:
    table = (
        f"{_PROVIDER_HEADER}\n"
        'name = "agent-switch"\n'
        f"base_url = {json.dumps(base + '/v1')}\n"
    )
    # Codex adds the env_key Bearer after http_headers, replacing a custom Authorization, so drop env_key.
    if not get_has_custom_authorization(headers or {}):
        table += f'env_key = "{_CODEX_ENV_KEY}"\n'
    table += (
        'wire_api = "responses"\n'
        "requires_openai_auth = false\n"
        f"stream_idle_timeout_ms = {_CODEX_STREAM_IDLE_TIMEOUT_MS}\n"
    )
    if headers:
        pairs = ", ".join(f"{json.dumps(name)} = {json.dumps(value)}" for name, value in headers.items())
        table += f"http_headers = {{ {pairs} }}\n"
    return table


_CODEX_PROVIDER_TABLES = (_PROVIDER_HEADER, _PROVIDER_HEADER[:-1] + ".")


def _codex_mcp_tables(servers: Optional[dict]) -> str:
    """[mcp_servers."<name>"] tables for the session config.toml; keys verified against the codex binary."""
    if not servers:
        return ""
    tables = ""
    for name, server in servers.items():
        tables += f'\n[mcp_servers.{json.dumps(name)}]\n'
        if server["transport"] == "stdio":
            tables += f"command = {json.dumps(server['command'])}\n"
            if server["args"]:
                tables += f"args = {json.dumps(server['args'])}\n"
            if server["env"]:
                pairs = ", ".join(
                    f"{json.dumps(key)} = {json.dumps(value)}"
                    for key, value in server["env"].items()
                )
                tables += f"env = {{ {pairs} }}\n"
        else:
            tables += f"url = {json.dumps(server['url'])}\n"
            if server["headers"]:
                pairs = ", ".join(
                    f"{json.dumps(key)} = {json.dumps(value)}"
                    for key, value in server["headers"].items()
                )
                tables += f"http_headers = {{ {pairs} }}\n"
    return tables


def _codex_native_mcp_flags(config: Path, servers: dict, env: dict) -> list:
    """-c mcp_servers.<name>=<inline table> flags for native launch; env is filled with header secrets.

    Nothing is written into the user's CODEX_HOME, so each server rides its own -c flag. A
    stdio env would land in argv if inlined, so it goes into a private 0700 wrapper script
    that becomes the command instead; an http header value goes into a uniquely named
    process env var that env_http_headers names.
    """
    flags = []
    header_count = 0
    for name, server in servers.items():
        if server["transport"] == "stdio":
            command, args = server["command"], server["args"]
            if server["env"]:
                script = config / f"mcp-{name}.sh"
                lines = [f"export {key}={shlex.quote(value)}" for key, value in server["env"].items()]
                lines.append("exec " + " ".join(shlex.quote(arg) for arg in (command, *args)))
                _write_private_text(script, "#!/bin/sh\n" + "\n".join(lines) + "\n")
                script.chmod(0o700)
                command, args = str(script), []
            table = f"{{command = {json.dumps(command)}"
            if args:
                table += f", args = {json.dumps(args)}"
            flags += ["-c", f"mcp_servers.{name}={table}}}"]
        else:
            table = f"{{url = {json.dumps(server['url'])}"
            if server["headers"]:
                pairs = []
                for header_name, value in server["headers"].items():
                    header_count += 1
                    env_name = f"AGENT_SWITCH_MCP_HDR_{header_count}"
                    env[env_name] = value
                    pairs.append(f"{json.dumps(header_name)} = {json.dumps(env_name)}")
                table += f", env_http_headers = {{ {', '.join(pairs)} }}"
            flags += ["-c", f"mcp_servers.{name}={table}}}"]
    return flags


def _merge_codex_config(
    existing: str,
    base: str,
    headers: Optional[dict] = None,
    mcp_servers: Optional[dict] = None,
) -> str:
    chunks = re.split(r"(?m)^(?=\[)", existing)  # preamble, then one chunk per table
    if not re.search(r"(?m)^\s*oss_provider\s*=", chunks[0]):
        if chunks[0] and not chunks[0].endswith("\n"):
            chunks[0] += "\n"
        chunks[0] += f'oss_provider = "{_CODEX_PROFILE}"\n'
    # This config.toml is agent-switch's own; drop every mcp_servers chunk first so a persisted
    # session never keeps an earlier run's servers, then append the ones mounted now (if any).
    text = "".join(
        c
        for c in chunks
        if not c.startswith(_CODEX_PROVIDER_TABLES) and not c.startswith("[mcp_servers")
    )
    if not text.endswith("\n"):
        text += "\n"
    if not text.endswith("\n\n"):
        text += "\n"
    return text + _codex_provider_table(base, headers) + _codex_mcp_tables(mcp_servers)


# Keep custom-model behavior aligned with Codex's own unknown-model fallback. This Apache-2.0 prompt is copied from openai/codex rust-v0.144.0 models-manager/prompt.md.
_CODEX_FALLBACK_PROMPT = Path(__file__).parent / "codex_fallback_prompt.md"


_CODEX_MODEL_CATALOG_MIN_VERSION = (0, 110, 0)


_CODEX_PATCH_LINE_ENDINGS_MIN_VERSION = (0, 148, 0)


# Codex 0.162.0 removed the flag (patches always keep line endings); writing it then only suppresses other warnings.
_CODEX_PATCH_LINE_ENDINGS_REMOVED_VERSION = (0, 162, 0)


# Older Codex reads --profile as a config.toml table, not <home>/<name>.config.toml.
_CODEX_PROFILE_MIN_VERSION = (0, 134, 0)


# Older Codex needs a path in every skills.config rule, so native --skill cannot disable by name.
_CODEX_SKILL_NAME_MIN_VERSION = (0, 117, 0)


# Older Codex sends no reasoning for a model without reasoning summaries, and older Pi has no samplingParams.
_CODEX_REASONING_REQUEST_MIN_VERSION = (0, 145, 0)


def _codex_supports_model_catalog() -> bool:
    executable = _which_with_install_dirs("codex")
    if executable is None:
        # A --no-launch recipe may be copied to another machine; assume a current Codex.
        return True
    version = _codex_executable_version(executable)
    return version is not None and version >= _CODEX_MODEL_CATALOG_MIN_VERSION


def _codex_supports_patch_line_endings() -> bool:
    executable = _which_with_install_dirs("codex")
    if executable is None:
        # Only --no-launch gets here without Codex; assume a current one, which has no such flag.
        return False
    version = _codex_executable_version(executable)
    return (
        version is not None
        and _CODEX_PATCH_LINE_ENDINGS_MIN_VERSION <= version < _CODEX_PATCH_LINE_ENDINGS_REMOVED_VERSION
    )


def _codex_model_catalog(
    model: dict,
    served_models: Optional[list] = None,
    compact_at: Optional[float] = None,
) -> dict:
    """Return conservative metadata for local models unknown to Codex's built-in catalog.

    Every model the server serves gets a row so Codex's /model picker can switch between
    them; the connected entry overrides its own row so the loaded or --context-length
    window wins. Only visibility "list" is picker-visible (show_in_picker in Codex's
    openai_models.rs); "none" and "hide" never appear in the menu.
    """
    base_instructions = _CODEX_FALLBACK_PROMPT.read_text(encoding = "utf-8")
    catalog = {served["id"]: served for served in served_models or []}
    catalog[model["id"]] = model
    entries = []
    for served in catalog.values():
        model_id = served["id"]
        entry = {
            "slug": model_id,
            "display_name": model_id,
            "description": "Model served by a local server",
            "supported_reasoning_levels": [],
            "shell_type": "default",
            "visibility": "list",
            "supported_in_api": True,
            "priority": 99,
            "availability_nux": None,
            "upgrade": None,
            "base_instructions": base_instructions,
            "supports_reasoning_summaries": False,
            "supports_reasoning_summary_parameter": False,
            "support_verbosity": False,
            "default_verbosity": None,
            "apply_patch_tool_type": "freeform",
            "truncation_policy": {"mode": "bytes", "limit": 10_000},
            "supports_parallel_tool_calls": False,
            "experimental_supported_tools": [],
        }
        window = served.get("context_length") or served.get("max_context_length")
        if window:
            entry["context_window"] = int(window)
            entry["max_context_window"] = int(window)
            if compact_at is not None:
                # ModelInfo carries a per-row auto_compact_token_limit (protocol/src/openai_models.rs),
                # so each model compacts against its own window, not the launch model's.
                entry["auto_compact_token_limit"] = int(int(window) * compact_at)
        entries.append(entry)
    return {"models": entries}


def write_codex_config(
    base: str,
    model: dict,
    home: Path,
    reasoning_effort: Optional[str] = None,
    headers: Optional[dict] = None,
    compact_at: Optional[float] = None,
    mcp_servers: Optional[dict] = None,
    served_models: Optional[list] = None,
) -> None:
    home.mkdir(parents = True, exist_ok = True)

    config = home / "config.toml"
    existing = config.read_text(encoding = "utf-8") if config.exists() else ""
    merged = _merge_codex_config(existing, base, headers, mcp_servers)
    if merged != existing:
        config.write_text(merged, encoding = "utf-8")
        # http_headers can carry a secret Authorization, so keep the file owner-only like the JSON configs.
        config.chmod(0o600)
        _echo_verbose(f"Updated {config}")

    # oss_provider here too: codex --oss picks the provider from it, and the profile layer must beat a user-set value (a built-in provider name) in config.toml.
    profile_text = (
        f'oss_provider = "{_CODEX_PROFILE}"\n'
        f'model_provider = "{_CODEX_PROFILE}"\n'
        f"model = {json.dumps(model['id'])}\n"
    )
    if _codex_supports_patch_line_endings():
        profile_text += (
            "suppress_unstable_features_warning = true\n"
            "features.apply_patch_preserve_line_endings = true\n"
        )
    catalog_written = False
    if _codex_supports_model_catalog() and _CODEX_FALLBACK_PROMPT.is_file():
        catalog = home / "model-catalog.json"
        catalog_text = json.dumps(
            _codex_model_catalog(model, served_models, compact_at), indent = 2
        ) + "\n"
        if not catalog.exists() or catalog.read_text(encoding = "utf-8") != catalog_text:
            catalog.write_text(catalog_text, encoding = "utf-8")
            _echo_verbose(f"Updated {catalog}")
        # Resolve relative to the profile file. This also survives WSL launching a Windows Codex binary, where a Linux absolute path inside TOML would not be usable.
        profile_text += f"model_catalog_json = {json.dumps(catalog.name)}\n"
        catalog_written = True

    window = model.get("context_length") or model.get("max_context_length")
    if window and not catalog_written:
        # With a catalog each row carries its own context_window and auto_compact_token_limit;
        # these globals would override every row for every model (models-manager/src/model_info.rs
        # with_config_overrides), so only the old-Codex path without a catalog needs them.
        profile_text += f"model_context_window = {int(window)}\n"
        if compact_at is not None:
            profile_text += f"model_auto_compact_token_limit = {int(int(window) * compact_at)}\n"
    if reasoning_effort:
        profile_text += f"model_reasoning_effort = {json.dumps(reasoning_effort)}\n"
    profile = home / f"{_CODEX_PROFILE}.config.toml"
    if not profile.exists() or profile.read_text(encoding = "utf-8") != profile_text:
        profile.write_text(profile_text, encoding = "utf-8")
        _echo_verbose(f"Updated {profile}")


def write_codex_subagent_bridge(
    base: str,
    key: str,
    model: dict,
    home: Path,
    *,
    yolo: bool,
    reasoning_effort: Optional[str] = None,
    headers: Optional[dict] = None,
    compact_at: Optional[float] = None,
) -> Path:
    """Write private config for an explicit local Codex child launched through MCP."""
    child_home = home / "child"
    write_codex_config(base, model, child_home, reasoning_effort, headers, compact_at)
    path = home / "subagent.json"
    _write_private_json(
        path,
        {
            "api_key": key,
            "codex_home": str(child_home),
            "bypass_permissions": yolo,
        },
    )
    return path


def _wsl_windows_user_profile(executable: str) -> Path:
    """Return the Windows user profile as a path accessible from WSL."""
    profile = os.environ.get("USERPROFILE", "").strip()
    if not profile:
        try:
            profile = subprocess.check_output(
                ["cmd.exe", "/d", "/c", "echo %USERPROFILE%"],
                text = True,
                encoding = "utf-8",
                # The path is the value: a corrupted home is worse than a loud failure.
                errors = "strict",
                stderr = subprocess.DEVNULL,
                cwd = str(Path(executable).parent),
            ).strip()
        except UnicodeDecodeError as exc:
            _fail(
                f"Could not read the Windows user profile for Codex ({exc}); "
                "set USERPROFILE in the WSL environment, for example through WSLENV."
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            _fail(f"Could not find the Windows user profile for Codex: {exc}")
    if not profile or profile == "%USERPROFILE%":
        _fail("Could not find the Windows user profile for Codex.")
    if profile.startswith("/"):
        return Path(profile)
    try:
        translated = subprocess.check_output(
            ["wslpath", "-u", profile],
            text = True,
            encoding = "utf-8",
            errors = "replace",
            stderr = subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        _fail(f"Could not translate Windows user profile {profile}: {exc}")
    if not translated:
        _fail(f"Could not translate Windows user profile {profile}.")
    return Path(translated)


def _codex_source_home(*, ignore_configured: bool = False) -> Path:
    configured = None if ignore_configured else os.environ.get("CODEX_HOME")
    if configured:
        if _wsl_windows_executable(["codex"]) and _looks_like_path(configured):
            if not configured.startswith("/"):
                try:
                    configured = subprocess.check_output(
                        ["wslpath", "-u", configured],
                        text = True,
                        encoding = "utf-8",
                        errors = "replace",
                        stderr = subprocess.DEVNULL,
                    ).strip()
                except (OSError, subprocess.CalledProcessError) as exc:
                    _fail(f"Could not translate Windows CODEX_HOME {configured}: {exc}")
                if not configured:
                    _fail("Could not translate Windows CODEX_HOME.")
        return Path(configured).expanduser()
    executable = _wsl_windows_executable(["codex"])
    if executable:
        return _wsl_windows_user_profile(executable) / ".codex"
    return Path.home() / ".codex"


def _get_codex_session_name(
    base: str, *, persist: bool, launch: bool, alias: Optional[str] = None,
) -> str:
    """The session dir name for base: a kept dir per codex home, since a thread's recorded path
    runs through it (rollout/src/recorder.rs:1770-1791), and a --no-persist or Windows codex
    dir of its own."""
    name = alias or base
    if not persist:
        # A launch's throwaway dir takes the name only as a prefix.
        return name if launch else f"{name}-isolated"
    if _wsl_windows_executable(["codex"]):
        # A Windows codex shares nothing, so it never meets a Linux codex's links.
        return f"{name}-windows"
    if alias or not os.environ.get("CODEX_HOME"):
        # An alias always shares ~/.<alias>.
        return name
    source = str(_codex_source_home().resolve(strict = False))
    if source == str((Path.home() / ".codex").resolve(strict = False)):
        return name
    return f"{name}-{hashlib.sha256(source.encode()).hexdigest()[:8]}"


def _share_codex_sqlite_home(source_home: Path, env: dict) -> None:
    # codex opens its SQLite state in the config's sqlite_home, else CODEX_SQLITE_HOME, else
    # CODEX_HOME (references/codex/codex-rs/core/src/config/mod.rs:276-286,4310-4315). A WAL
    # database must not open through a link, so point codex at the user's home, unless the
    # shell already names one.
    if not (os.environ.get("CODEX_SQLITE_HOME") or "").strip():
        env["CODEX_SQLITE_HOME"] = str(source_home)


def write_codex_user_sessions(home: Path, env: dict, *, alias: Optional[str] = None) -> bool:
    """Link the user's own codex thread history into the session CODEX_HOME, so native codex
    and this session resume each other's threads; never copies. A codex-<x> alias shares
    ~/.<alias>, by the usual convention. False when this session keeps its own history."""
    if _wsl_windows_executable(["codex"]):
        _echo_verbose(_CODEX_WSL_HISTORY_NOTE)
        return False
    source_home = Path.home() / f".{alias}" if alias else _codex_source_home()
    if alias and not source_home.is_dir():
        _echo_verbose(
            f"Note: {source_home} is not a directory, so this session keeps its own history "
            "instead of sharing it."
        )
        return False
    for name in (*_CODEX_USER_SESSION_DIRS, *_CODEX_USER_SESSION_FILES):
        if not link_user_store(
            source_home / name, home / name, is_file = name in _CODEX_USER_SESSION_FILES,
        ):
            _fail(
                f"Couldn't link your codex {source_home / name} into the session "
                f"({home / name}), and agent-switch never copies session history; fix that and "
                "re-run."
            )
    _share_codex_sqlite_home(source_home, env)
    return True


def _drop_codex_user_session_links(home: Path) -> None:
    """Drop the links to the user's history a sharing run left in a kept home; real history the
    session wrote stays."""
    for name in (*_CODEX_USER_SESSION_DIRS, *_CODEX_USER_SESSION_FILES):
        target = home / name
        # agent-switch makes a hard link only to the user's own file.
        if target.is_symlink() or _is_junction(target) or (
            target.is_file() and target.stat().st_nlink > 1
        ):
            _remove_overlay_entry(target)


def write_codex_parent_overlay(
    overlay: Path,
    *,
    routing: Optional[str] = _CODEX_SUBAGENT_ROUTING_INSTRUCTIONS,
    skills: Optional[dict] = None,
    should_copy_skills: bool = False,
    env: Optional[dict] = None,
    should_share_history: bool = True,
) -> Path:
    """Preserve the user's Codex home while adding session routing or injected skills; the
    user's thread history is linked, and env gets the SQLite home that goes with it, unless
    should_share_history is off."""
    manifest_path = overlay / _CODEX_PARENT_OVERLAY_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding = "utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        manifest = None
    source_home = _codex_source_home()
    overlay_key = str(overlay.resolve(strict = False))
    source_key = str(source_home.resolve(strict = False))
    if source_key == overlay_key:
        previous_source = manifest.get("source_home") if isinstance(manifest, dict) else None
        if isinstance(previous_source, str) and previous_source:
            candidate = Path(previous_source).expanduser()
            if str(candidate.resolve(strict = False)) != overlay_key:
                source_home = candidate
            else:
                source_home = _codex_source_home(ignore_configured = True)
        else:
            source_home = _codex_source_home(ignore_configured = True)
    is_windows_codex = bool(_wsl_windows_executable(["codex"]))
    is_shared = should_share_history and not is_windows_codex
    if is_windows_codex:
        _echo_verbose(_CODEX_WSL_HISTORY_NOTE)
    if is_shared and env is not None:
        _share_codex_sqlite_home(source_home, env)
    elif not is_shared:
        # An overlay of its own that shares nothing: drop links a sharing run could have left.
        _drop_codex_user_session_links(overlay)
    # Never a SQLite file: its -wal and -shm would land beside the link.
    sqlite = (
        tuple(child.name for child in source_home.iterdir() if ".sqlite" in child.name)
        if source_home.is_dir() else ()
    )
    write_native_overlay(
        overlay, source_home, manifest_name = _CODEX_PARENT_OVERLAY_MANIFEST,
        excluded = (
            *(("AGENTS.md", "AGENTS.override.md") if routing is not None else ()), *sqlite,
            # Nothing of the user's history: not as a link of its own, nor as an ordinary entry.
            *(() if is_shared else (*_CODEX_USER_SESSION_DIRS, *_CODEX_USER_SESSION_FILES)),
        ),
        copy_directories = {"agents", "skills", "rules", "plugins", "marketplaces"},
        skills = skills,
        should_copy_skills = should_copy_skills,
        shared = _CODEX_USER_SESSION_DIRS if is_shared else (),
        shared_files = _CODEX_USER_SESSION_FILES if is_shared else (),
    )

    if routing is None:
        return overlay
    inherited = ""
    instruction_name = "AGENTS.md"
    for candidate in (source_home / "AGENTS.override.md", source_home / "AGENTS.md"):
        try:
            text = candidate.read_text(encoding = "utf-8")
        except FileNotFoundError:
            continue
        except OSError as exc:
            _fail(f"Could not preserve Codex instructions from {candidate}: {exc}")
        if text.strip():
            inherited = text.rstrip()
            instruction_name = candidate.name
            break

    other_name = "AGENTS.md" if instruction_name == "AGENTS.override.md" else "AGENTS.override.md"
    other = overlay / other_name
    if other.is_file() or other.is_symlink():
        other.unlink()
    combined = f"{inherited}\n\n{routing}\n" if inherited else f"{routing}\n"
    _write_private_text(overlay / instruction_name, combined)
    return overlay


# codex keys a hook approval by <file>:<event>:<group>:<handler> under the canonical CODEX_HOME
# and hashes only the hook itself (references/codex/codex-rs/hooks/src/lib.rs:125-133,
# hooks/src/engine/discovery.rs:981-993), so a session home that reads the user's files carries
# the user's approvals under its own keys; codex still checks each hash. -c splits its key on
# dots (config/src/overrides.rs:22), so the keyed table rides as the value.
def _get_codex_hook_flags(source_home: Path, home: Path, names: tuple) -> list:
    try:
        import tomllib
    except ImportError:
        if (source_home / "hooks.json").is_file():
            _echo_verbose(
                "Note: Python 3.10 can't read your codex hook approvals, so codex asks you to "
                "review your hooks in this session.",
                err = True,
            )
        return []
    try:
        config = tomllib.loads((source_home / "config.toml").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return []
    hooks = config.get("hooks")
    states = hooks.get("state") if isinstance(hooks, dict) else None
    source, target = source_home.resolve(), home.resolve()
    entries = []
    for key, state in states.items() if isinstance(states, dict) else ():
        for name in names:
            prefix = f"{source / name}:"
            if key.startswith(prefix) and isinstance(state, dict):
                fields = ", ".join(
                    f"{field} = {json.dumps(value)}"
                    for field, value in state.items() if isinstance(value, (str, bool))
                )
                entries.append(f"{json.dumps(f'{target / name}:{key[len(prefix):]}')} = {{ {fields} }}")
    return ["-c", f"hooks.state={{ {', '.join(entries)} }}"] if entries else []


# Injected skills live in $CODEX_HOME/skills, which Codex keeps only as a deprecated user root
# (references/codex/codex-rs/ext/skills/src/host_roots.rs:96-97).
def _get_codex_skill_flags(root: Path, skills: Optional[dict]) -> list:
    rules = []
    for name in skills or {}:
        path = _agent_config_path(root / name / "SKILL.md", ["codex"])
        rules += [
            f"{{ name = {json.dumps(name)}, enabled = false }}",
            f"{{ path = {json.dumps(path)}, enabled = true }}",
        ]
    return ["-c", f"skills.config=[{', '.join(rules)}]"] if rules else []


def _codex_subagent_flags(path: Path) -> list[str]:
    command = sys.executable
    package_root = str(Path(__file__).resolve().parents[2])
    bootstrap = (
        f"import sys;sys.path.insert(0,{json.dumps(package_root)});"
        f"from {_CODEX_SUBAGENT_MCP_MODULE} import main;main()"
    )
    args = ["-c", bootstrap, str(path)]
    if _wsl_windows_executable(["codex"]):
        command = "wsl.exe"
        args = [
            "-d",
            os.environ["WSL_DISTRO_NAME"],
            "--",
            sys.executable,
            "-c",
            bootstrap,
            str(path),
        ]
    server = (
        "{ "
        f"command = {json.dumps(command)}, "
        f"args = {json.dumps(args)}, "
        f"required = true, enabled_tools = [{json.dumps(_CODEX_SUBAGENT_MCP_TOOL)}], "
        'default_tools_approval_mode = "approve", '
        "startup_timeout_sec = 15, tool_timeout_sec = 3600 }"
    )
    return ["-c", f"mcp_servers.{_CODEX_SUBAGENT_MCP_SERVER}={server}"]


def codex(
    ctx: typer.Context,
    model: Optional[str] = _MODEL_OPTION,
    api_key: Optional[list[str]] = _KEY_OPTION,
    header: Optional[list[str]] = _HEADER_OPTION,
    launch: bool = _LAUNCH_OPTION,
    _verbose: bool = _VERBOSE_OPTION,
    max_seq_length: int = _CONTEXT_OPTION,
    reasoning: Optional[Literal["on", "off", "auto"]] = _REASONING_OPTION,
    reasoning_effort: Optional[str] = _REASONING_EFFORT_OPTION,
    temperature: Optional[float] = _TEMPERATURE_OPTION,
    top_p: Optional[float] = _TOP_P_OPTION,
    top_k: Optional[int] = _TOP_K_OPTION,
    min_p: Optional[float] = _MIN_P_OPTION,
    repetition_penalty: Optional[float] = _REPETITION_PENALTY_OPTION,
    presence_penalty: Optional[float] = _PRESENCE_PENALTY_OPTION,
    compact_at: Optional[float] = _COMPACT_AT_OPTION,
    model_load: bool = _MODEL_LOAD_OPTION,
    url: Optional[list[str]] = _URL_OPTION,
    provider: Optional[ProviderName] = _PROVIDER_OPTION,
    yolo: bool = _YOLO_OPTION,
    persist: Optional[bool] = _CODEX_PERSIST_OPTION,
    as_subagent: bool = _AS_SUBAGENT_OPTION,
    mcp: Optional[list[str]] = _MCP_OPTION,
    mcp_all: bool = _MCP_ALL_OPTION,
    mcp_url: Optional[list[str]] = _MCP_URL_OPTION,
    mcp_oauth_url: Optional[list[str]] = _MCP_OAUTH_URL_OPTION,
    mcp_header: Optional[list[str]] = _MCP_HEADER_OPTION,
    mcp_stdio: Optional[list[str]] = _MCP_STDIO_OPTION,
    mcp_env: Optional[list[str]] = _MCP_ENV_OPTION,
    skill: Optional[list[str]] = _SKILL_OPTION,
    skill_set: Optional[list[str]] = _SKILL_SET_OPTION,
):
    """Point OpenAI Codex at a local model server and start it."""
    alias = ctx.meta.get(_ALIAS_META)
    install_hint = _npm_install_hint("@openai/codex")
    executable = None
    if not alias or url or provider:
        executable = _require_agent_for_launch("codex", install_hint, launch)
    # Validate the MCP selection before _connect, so a registry error fails fast.
    mcp_servers = load_mcp_servers(
        mcp,
        should_mount_all = mcp_all,
        urls = mcp_url,
        oauth_urls = mcp_oauth_url,
        headers = mcp_header,
        stdios = mcp_stdio,
        envs = mcp_env,
        as_subagent = as_subagent,
    )
    skills = load_skills(skill, skill_set, as_subagent = as_subagent)
    target, headers = _resolve_target(url, provider, api_key, header, ctx = ctx, launch = launch)
    raw_persist = persist
    persist = True if persist is None else persist
    if target is None:
        _refuse_local_only(
            model = model,
            max_seq_length = max_seq_length,
            reasoning = reasoning,
            reasoning_effort = reasoning_effort,
            temperature = temperature,
            top_p = top_p,
            top_k = top_k,
            min_p = min_p,
            repetition_penalty = repetition_penalty,
            presence_penalty = presence_penalty,
            compact_at = compact_at,
            api_key = api_key,
            header = header,
            model_load = model_load,
            as_subagent = as_subagent,
            persist = raw_persist,
            persist_default = None,
        )
    if alias and as_subagent:
        _fail("--as-subagent is not supported for agent aliases.")
    if alias and skills:
        _fail(
            "--skill and --skill-set are not supported for codex aliases: the alias sets "
            "its own CODEX_HOME; use `agent-switch codex`."
        )
    if alias and target is None:
        _check_alias(alias)
    should_copy_skills = bool(skills and _wsl_windows_executable(["codex"]))
    if should_copy_skills:
        _echo_verbose(
            "Note: codex runs as a Windows program, so injected skills are copied; "
            "restart to pick up edits."
        )
    if target is None:
        # Native --skill writes name-only rules; --no-launch or unparseable keeps going.
        version = _codex_executable_version(executable) if executable and skills else None
        if version is not None and version < _CODEX_SKILL_NAME_MIN_VERSION:
            _fail(
                f"Codex {'.'.join(map(str, version))} is too old for --skill/--skill-set; "
                f"0.117.0 or newer is needed. Upgrade it with: {install_hint}"
            )
        # Without injected skills, native launch leaves CODEX_HOME untouched.
        # A --skill overlay is kept, so the threads codex records through it stay resumable.
        session_name = _get_codex_session_name("codex-native", persist = True, launch = launch)
        with _session_config(session_name, launch, persist = bool(skills)) as config:
            env = {}
            mcp_flags = _codex_native_mcp_flags(config, mcp_servers or {}, env)
            skill_flags = []
            if skills:
                home = write_codex_parent_overlay(
                    config / "home", routing = None, skills = skills,
                    should_copy_skills = should_copy_skills, env = env,
                )
                env["CODEX_HOME"] = str(home)
                skill_flags = [
                    *_get_codex_skill_flags(home / "skills", skills),
                    *_get_codex_hook_flags(_codex_source_home(), home, ("hooks.json", "config.toml")),
                ]
            else:
                # Threads codex wrote into an earlier overlay are moved aside, never removed, and
                # the history links stay for the threads it recorded through them.
                remove_native_overlay(
                    config / "home",
                    shared = (*_CODEX_USER_SESSION_DIRS, *_CODEX_USER_SESSION_FILES),
                    manifest_name = _CODEX_PARENT_OVERLAY_MANIFEST,
                    should_keep_shared_links = True,
                )
            command = _agent_command(
                alias,
                "codex",
                [
                    *mcp_flags,
                    *skill_flags,
                    *_yolo_command_flags("codex", yolo),
                    *_drop_overridden_args("codex", ctx.args, _yolo_command_flags("codex", yolo)),
                ],
            )
            _run_native(
                alias or "codex",
                env,
                command,
                launch = launch,
                install_hint = install_hint,
            )
        return
    # Both routed paths launch with --profile agent_switch; --no-launch or unparseable keeps going.
    version = _codex_executable_version(executable) if executable else None
    if version is not None and version < _CODEX_PROFILE_MIN_VERSION:
        _fail(
            f"Codex {'.'.join(map(str, version))} is too old for --url/--provider; "
            f"0.134.0 or newer is needed. Upgrade it with: {install_hint}"
        )
    codex_effort = _codex_reasoning_effort(reasoning, reasoning_effort)
    if codex_effort and not _agent_version_at_least("codex", _CODEX_REASONING_REQUEST_MIN_VERSION):
        codex_effort = None
    server_options = ServerOptions(
        reasoning = reasoning,
        reasoning_effort = reasoning_effort,
        temperature = temperature,
        top_p = top_p,
        top_k = top_k,
        min_p = min_p,
        repetition_penalty = repetition_penalty,
        presence_penalty = presence_penalty,
        carried = _REASONING_FIELDS if codex_effort else frozenset(),
        provider = target.name,
    )
    base, key, entry = _connect(
        model,
        LoadOptions(max_seq_length, model_load),
        server_options = server_options,
        target = target,
        needs = ("/v1/responses",),
    )
    if compact_at is not None and compact_at > _CODEX_COMPACT_CEILING:
        _echo_verbose(
            f"Warning: Codex caps auto-compaction at 90% of the window, so --compact-at "
            f"{compact_at} acts as {_CODEX_COMPACT_CEILING}.",
            err = True,
        )
    if as_subagent:
        session_name = _get_codex_session_name("codex-subagent", persist = persist, launch = launch)
        with _session_config(session_name, launch, persist = persist) as home:
            bridge_config = write_codex_subagent_bridge(
                base,
                key,
                entry,
                home,
                yolo = yolo,
                reasoning_effort = codex_effort,
                headers = headers,
                compact_at = compact_at,
            )
            parent_env = {}
            parent_home = write_codex_parent_overlay(
                home / "parent", env = parent_env, should_share_history = persist,
            )
            command = [
                "codex",
                *_codex_subagent_flags(bridge_config),
                *_get_codex_hook_flags(
                    _codex_source_home(), parent_home, ("hooks.json", "config.toml"),
                ),
                *_yolo_command_flags("codex", yolo),
                *_drop_overridden_args("codex", ctx.args, _yolo_command_flags("codex", yolo)),
            ]
            _echo_verbose(
                "A local agent is available. Ask Codex to spawn a local agent."
            )
            _run(
                base,
                entry,
                {"CODEX_HOME": str(parent_home), **parent_env},
                command,
                launch = launch,
                install_hint = install_hint,
                # A throwaway parent shares nothing, through an inherited one either.
                unset_env = () if persist else ("CODEX_SQLITE_HOME",),
            )
        return
    served_models = _get_served_models(target, key, entry["id"])
    # A codex-<x> alias gets its own kept home and runs plain codex, since the alias would set
    # its own CODEX_HOME over the session's.
    session_name = _get_codex_session_name(
        "codex", persist = persist, launch = launch, alias = alias,
    )
    with _session_config(session_name, launch, persist = persist) as home:
        write_codex_config(
            base, entry, home, codex_effort, headers, compact_at, mcp_servers, served_models
        )
        write_skills(home / "skills", skills, should_copy = should_copy_skills)
        # The session config.toml is agent-switch's own, so only the user's hooks.json comes in.
        source_home = Path.home() / f".{alias}" if alias else _codex_source_home()
        hook_flags = []
        if not _wsl_windows_executable(["codex"]) and (source_home / "hooks.json").is_file():
            _link_overlay_entry(
                source_home / "hooks.json", home / "hooks.json", should_copy_directory = False,
            )
            hook_flags = _get_codex_hook_flags(source_home, home, ("hooks.json",))
        elif (home / "hooks.json").is_symlink():
            (home / "hooks.json").unlink()
        command = [
            "codex",
            "--oss",
            "--profile",
            _CODEX_PROFILE,
            *_get_codex_skill_flags(home / "skills", skills),
            *hook_flags,
            *_yolo_command_flags("codex", yolo),
            *_drop_overridden_args(
                "codex",
                ctx.args,
                ["--oss", "--profile", _CODEX_PROFILE, *_yolo_command_flags("codex", yolo)],
            ),
        ]
        env = {_CODEX_ENV_KEY: key, "CODEX_HOME": str(home)}
        # CODEX_HOME stays the session's, so a /model pick lands in its agent_switch profile.
        unset_env = _CODEX_ENV_UNSET
        if not persist or _wsl_windows_executable(["codex"]):
            # A kept --no-persist or Windows codex dir is its own, never the shared one; drop
            # links a sharing run could have left there.
            _drop_codex_user_session_links(home)
        if not (persist and write_codex_user_sessions(home, env, alias = alias)):
            # Its own history only, so an inherited SQLite home must not record its threads.
            unset_env = (*_CODEX_ENV_UNSET, "CODEX_SQLITE_HOME")
        _run(
            base,
            entry,
            env,
            command,
            launch = launch,
            install_hint = install_hint,
            unset_env = unset_env,
        )
