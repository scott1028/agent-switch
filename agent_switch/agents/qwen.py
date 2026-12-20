# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the agent-switch authors. See LICENSE.

"""Launch Qwen Code natively or with an isolated Chat Completions model catalog."""

import contextlib
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Optional

import typer

from agent_switch.core.install import _npm_install_hint, _require_agent_for_launch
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
from agent_switch.core.options import (
    LoadOptions,
    ServerOptions,
    _ALL_REQUEST_FIELDS,
    _AS_SUBAGENT_OPTION,
    _COMPACT_AT_OPTION,
    _COMPACT_KEEP_OPTION,
    _CONTEXT_OPTION,
    _HEADER_OPTION,
    _KEY_OPTION,
    _LAUNCH_OPTION,
    _MAX_TOKENS_OPTION,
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
    _PERSIST_OPTION,
    _PRESENCE_PENALTY_OPTION,
    _PROVIDER_OPTION,
    _REASONING_EFFORT_OPTION,
    _REASONING_OPTION,
    _REPETITION_PENALTY_OPTION,
    _SKILL_OPTION,
    _SKILL_SET_OPTION,
    _TEMPERATURE_OPTION,
    _TOP_K_OPTION,
    _TOP_P_OPTION,
    _URL_OPTION,
    _VERBOSE_OPTION,
    _YOLO_OPTION,
    _agent_output_limit,
    _drop_overridden_args,
    _echo_verbose,
    _fail,
    _refuse_local_only,
    _yolo_command_flags,
)
from agent_switch.core.platform import _wsl_windows_executable
from agent_switch.core.session import _agent_config_path, _agents_config_root, _session_config
from agent_switch.core.skills import load_skills, write_skills
from agent_switch.core.storage import _parse_jsonc, _subdict, _write_private_json


_PROVIDER_ID = "agent-switch"
_MODEL_PREFIX = _PROVIDER_ID + "/"


@contextlib.contextmanager
def _qwen_config(launch: bool):
    if launch:
        with _session_config("qwen", True) as config:
            yield config.resolve()
        return
    with _session_config("qwen-recipes", False) as recipes:
        config = Path(tempfile.mkdtemp(prefix = "qwen-", dir = recipes)).resolve()
        try:
            yield config
        except BaseException:
            shutil.rmtree(config, ignore_errors = True)
            raise


def _qwen_mcp_flags(config: Path, servers: dict, command: list) -> list:
    if not servers:
        return []
    entries = {}
    for name, server in servers.items():
        if server["transport"] == "stdio":
            entries[name] = {field: server[field] for field in ("command", "args", "env")}
        else:
            entries[name] = {"httpUrl": server["url"], "headers": server["headers"]}
    path = config / "mcp.json"
    _write_private_json(path, {"mcpServers": entries})
    return ["--mcp-config", _agent_config_path(path, command)]


def _qwen_system_overlay(
    config: Path, command: list, *, skills_root: Optional[Path] = None,
    compact_at: Optional[float] = None,
) -> dict:
    system_var = "QWEN_CODE_SYSTEM_SETTINGS_PATH"
    defaults_var = "QWEN_CODE_SYSTEM_DEFAULTS_PATH"
    is_windows_on_wsl = bool(_wsl_windows_executable(command))
    if os.name == "nt" or is_windows_on_wsl:
        default_system = r"C:\ProgramData\qwen-code\settings.json"
    elif sys.platform == "darwin":
        default_system = "/Library/Application Support/QwenCode/settings.json"
    else:
        default_system = "/etc/qwen-code/settings.json"
    system_path = os.environ.get(system_var) or default_system
    windows_system = PureWindowsPath(system_path)
    if is_windows_on_wsl and windows_system.is_absolute():
        try:
            local_path = subprocess.check_output(
                ["wslpath", "-u", system_path],
                text = True, encoding = "utf-8", errors = "replace",
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            _fail(f"Could not translate Windows Qwen system settings path {system_path}: {exc}")
        if not local_path:
            _fail(f"Could not translate Windows Qwen system settings path {system_path}.")
        system = Path(local_path)
        sibling_defaults = str(windows_system.with_name("system-defaults.json"))
    else:
        system = Path(system_path)
        sibling_defaults = str(system.absolute().with_name("system-defaults.json"))
    try:
        settings = _parse_jsonc(system.read_text(encoding = "utf-8-sig"))
    except FileNotFoundError:
        settings = {}
    except (ValueError, OSError):
        _fail(f"Could not read Qwen system settings at {system}.")
    if not isinstance(settings, dict):
        _fail(f"Qwen system settings at {system} must be a JSON object.")
    if skills_root is not None:
        skill_settings = _subdict(settings, "skills")
        directories = skill_settings.get("directories")
        # Qwen appends this after system defaults, user and project directories.
        skill_settings["directories"] = [
            *(directories if isinstance(directories, list) else []),
            _agent_config_path(skills_root, command),
        ]
    if compact_at is not None:
        _subdict(settings, "context")["autoCompactThreshold"] = compact_at
    overlay = config / "system-settings.json"
    _write_private_json(overlay, settings)
    env = {system_var: _agent_config_path(overlay, command)}
    configured_defaults = os.environ.get(defaults_var)
    if is_windows_on_wsl or not configured_defaults:
        env[defaults_var] = configured_defaults or sibling_defaults
    return env


def _write_qwen_route(
    config: Path, command: list, base: str, key: str, models: list, target, headers: dict,
    server_options: ServerOptions, max_tokens: Optional[int],
) -> None:
    provider_names = {upstream.server: upstream.name for upstream in target.upstreams}
    # Each config defines its own credential variable, so another session or .env won't seed it.
    env_key = "AGENT_SWITCH_QWEN_KEY_" + secrets.token_hex(8).upper()
    entries = []
    for model in models:
        model_id = model["id"]
        provider = provider_names[model_id.partition(":")[0]] if provider_names else target.name
        window = model["context_length"]
        extra_body = server_options._replace(provider = provider).request_body()
        entry = {
            "id": _MODEL_PREFIX + model_id,
            "name": model_id,
            "baseUrl": f"{base}/v1",
            "wireApi": "chat-completions",
            "envKey": env_key,
            "generationConfig": {
                "contextWindowSize": window,
                "customHeaders": headers,
                "samplingParams": {"max_tokens": _agent_output_limit(window, max_tokens)},
                # Qwen looks up the namespaced id and sends the server's id on the wire.
                "extra_body": {**extra_body, "model": model_id},
            },
        }
        supports_image = model.get("supports_image")
        if isinstance(supports_image, bool):
            entry["capabilities"] = {"vision": supports_image}
            entry["generationConfig"]["modalities"] = {"image": supports_image}
        entries.append(entry)
    # The private QWEN_HOME moves Qwen's default user skill directory.
    user_home = Path(os.environ.get("QWEN_HOME") or "~/.qwen")
    user_skills = user_home / "skills"
    user_skills_dir = (
        _agent_config_path(user_skills, command) if user_skills.is_absolute() else str(user_skills)
    )
    # It hides the user's settings.json too, which holds the user hooks (such as herdr's) and
    # their off switch; a Windows qwen keeps that file in a home agent-switch does not read.
    user_settings_path = user_home.expanduser() / "settings.json"
    user_hooks = {}
    if not _wsl_windows_executable(command) and user_settings_path.is_file():
        try:
            user_settings = _parse_jsonc(user_settings_path.read_text(encoding = "utf-8-sig"))
        except (ValueError, OSError):
            _echo_verbose(
                f"Warning: couldn't parse {user_settings_path}; your Qwen hooks won't run in "
                "this session.",
                err = True,
            )
            user_settings = None
        if isinstance(user_settings, dict):
            user_hooks = {
                name: user_settings[name] for name in ("hooks", "disableAllHooks")
                if name in user_settings
            }
    # Qwen replaces arrays within a provider, so a project's OpenAI catalog needs its own key.
    _write_private_json(config / "settings.json", {
        "env": {env_key: key},
        "modelProviders": {_PROVIDER_ID: entries},
        "providerProtocol": {_PROVIDER_ID: "openai"},
        "skills": {"directories": [user_skills_dir]},
        **user_hooks,
    })


def qwen(
    ctx: typer.Context,
    model: Optional[str] = _MODEL_OPTION,
    url: Optional[list[str]] = _URL_OPTION,
    provider: Optional[str] = _PROVIDER_OPTION,
    max_seq_length: int = _CONTEXT_OPTION,
    max_tokens: Optional[int] = _MAX_TOKENS_OPTION,
    reasoning: Optional[str] = _REASONING_OPTION,
    reasoning_effort: Optional[str] = _REASONING_EFFORT_OPTION,
    temperature: Optional[float] = _TEMPERATURE_OPTION,
    top_p: Optional[float] = _TOP_P_OPTION,
    top_k: Optional[int] = _TOP_K_OPTION,
    min_p: Optional[float] = _MIN_P_OPTION,
    repetition_penalty: Optional[float] = _REPETITION_PENALTY_OPTION,
    presence_penalty: Optional[float] = _PRESENCE_PENALTY_OPTION,
    compact_at: Optional[float] = _COMPACT_AT_OPTION,
    compact_keep: Optional[float] = _COMPACT_KEEP_OPTION,
    api_key: Optional[list[str]] = _KEY_OPTION,
    header: Optional[list[str]] = _HEADER_OPTION,
    launch: bool = _LAUNCH_OPTION,
    _verbose: bool = _VERBOSE_OPTION,
    yolo: bool = _YOLO_OPTION,
    persist: bool = _PERSIST_OPTION,
    model_load: bool = _MODEL_LOAD_OPTION,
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
    """Point Qwen Code at a local model server and start it."""
    if as_subagent:
        _fail("--as-subagent is not supported for qwen yet.")
    if compact_keep is not None:
        _fail("--compact-keep is not supported for qwen yet.")
    alias = ctx.meta.get(_ALIAS_META)
    is_local = bool(url or provider)
    if alias and is_local:
        _fail("Qwen aliases run natively only. For --url/--provider, use `agent-switch qwen`.")
    install_hint = _npm_install_hint("@qwen-code/qwen-code")
    if alias:
        _check_alias(alias)
    else:
        _require_agent_for_launch("qwen", install_hint, launch)
    mcp_servers = load_mcp_servers(
        mcp, should_mount_all = mcp_all, urls = mcp_url, oauth_urls = mcp_oauth_url,
        headers = mcp_header, stdios = mcp_stdio, envs = mcp_env,
    ) or {}
    skills = load_skills(skill, skill_set)
    executable = ["bash" if alias else "qwen"]
    flags = _yolo_command_flags("qwen", yolo)
    overrides = ["--yolo"] if yolo else []
    if not is_local:
        _refuse_local_only(
            model = model, max_seq_length = max_seq_length, max_tokens = max_tokens,
            reasoning = reasoning, reasoning_effort = reasoning_effort,
            temperature = temperature, top_p = top_p, top_k = top_k, min_p = min_p,
            repetition_penalty = repetition_penalty, presence_penalty = presence_penalty,
            compact_at = compact_at, api_key = api_key, header = header, model_load = model_load,
            persist = persist,
        )
        session = _qwen_config(launch) if mcp_servers or skills else contextlib.nullcontext()
        with session as config:
            if mcp_servers:
                flags = [*_qwen_mcp_flags(config, mcp_servers, executable), *flags]
            env = {}
            if skills:
                root = config / "skills"
                write_skills(root, skills, should_copy = bool(_wsl_windows_executable(executable)))
                env = _qwen_system_overlay(config, executable, skills_root = root)
            args = _drop_overridden_args(
                "qwen", ctx.args, [*flags, *overrides], redact_values = ("--mcp-config",),
            )
            command = _agent_command(alias, "qwen", [*flags, *args])
            _run_native(alias or "qwen", env, command, launch = launch, install_hint = install_hint)
        return

    target, headers = _resolve_target(url, provider, api_key, header, ctx = ctx, launch = launch)
    server_options = ServerOptions(
        reasoning = reasoning, reasoning_effort = reasoning_effort, temperature = temperature,
        top_p = top_p, top_k = top_k, min_p = min_p, repetition_penalty = repetition_penalty,
        presence_penalty = presence_penalty, carried = _ALL_REQUEST_FIELDS,
    )
    models = []
    base, key, entry = _connect(
        model, LoadOptions(max_seq_length, model_load), target = target,
        server_options = server_options if not target.upstreams else ServerOptions(),
        proxy_models = models,
    )
    if not target.upstreams:
        models = _get_served_models(target, key, entry["id"])
    models = [entry, *(served for served in models if served["id"] != entry["id"])]
    flags = ["--auth-type", "openai", "--model", _MODEL_PREFIX + entry["id"], *flags]
    allow_flag = "--allowed-mcp-server-names"
    overrides = [
        "--openai-api-key", "key", "--openai-base-url", "url", "--mcp-config", "file",
        allow_flag, "--bare", *overrides,
    ]
    args = _drop_overridden_args(
        "qwen", ctx.args, [*flags, *overrides], array_flags = (allow_flag,),
        redact_values = ("--openai-api-key", "--mcp-config", "--openai-base-url"),
    )
    with _qwen_config(launch) as config:
        allowed = [f"{allow_flag}={name}" for name in (list(mcp_servers) or [""])]
        mcp_flags = _qwen_mcp_flags(config, mcp_servers, executable)
        command = [*executable, *mcp_flags, *allowed, *flags, *args]
        if skills:
            write_skills(config / "skills", skills, should_copy = bool(_wsl_windows_executable(command)))
        runtime = (_agents_config_root() / "qwen-runtime").resolve() if persist else config
        runtime.mkdir(parents = True, exist_ok = True, mode = 0o700)
        env = {
            "QWEN_HOME": _agent_config_path(config, command),
            "QWEN_RUNTIME_DIR": _agent_config_path(runtime, command),
        }
        if compact_at is not None:
            env.update(_qwen_system_overlay(config, command, compact_at = compact_at))
        _write_qwen_route(
            config, command, base, key, models, target, headers, server_options, max_tokens,
        )
        # Bare mode skips the settings file that defines the route.
        _run(
            base, entry, env, command, launch = launch, install_hint = install_hint,
            unset_env = ("QWEN_CODE_SIMPLE",),
        )
