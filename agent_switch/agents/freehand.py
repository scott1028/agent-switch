# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the agent-switch authors. See LICENSE.

"""`agent-switch freehand`: launch with a private FreeHand profile."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Literal, Optional

import typer

from agent_switch.core.install import _require_agent_for_launch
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
    ProviderName,
    ServerOptions,
    _ALL_REQUEST_FIELDS,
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
    _agent_output_limit,
    _drop_overridden_args,
    _echo_verbose,
    _fail,
    _get_compaction_keep,
    _refuse_local_only,
    _warn_compact_keep_ignored,
)
from agent_switch.core.platform import _wsl_windows_executable
from agent_switch.core.proxy import start_proxy
from agent_switch.core.session import _agent_config_path, _locked_file, _session_config
from agent_switch.core.skills import load_skills, write_skills
from agent_switch.core.storage import _read_json_object, _write_private_json


_INSTALL_HINT = "uv tool install freehand-ai"
_KEY_ENV = "AGENT_SWITCH_FREEHAND_API_KEY"
_FREEHAND_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


def _write_freehand_profile(home: Path, config: dict) -> None:
    user_home = Path(os.environ.get("FREEHAND_HOME") or Path.home() / ".freehand")
    settings_path = home / "config.json"
    settings = _read_json_object(settings_path)
    if settings is None:
        _fail(f"Could not read {settings_path}; fix the FreeHand profile and re-run.")
    user_settings = {} if home.resolve() == user_home.resolve() else _read_json_object(user_home / "config.json")
    user_projects = (user_settings or {}).get("projects")
    if isinstance(user_projects, dict):
        projects = {key: level for key, level in user_projects.items() if level in ("trusted", "untrusted")}
        if projects:
            saved = settings.get("projects")
            settings["projects"] = {**projects, **(saved if isinstance(saved, dict) else {})}

    for key in ("gateway", "compaction", "model_options", "request_extra", "reasoning_effort", "mcp_servers"):
        settings.pop(key, None)
    settings.update(config)

    with tempfile.TemporaryDirectory(dir = home) as staging:
        settings_stage = Path(staging) / settings_path.name
        _write_private_json(settings_stage, settings)
        os.replace(settings_stage, settings_path)


def freehand(
    ctx: typer.Context,
    model: Optional[str] = _MODEL_OPTION,
    url: Optional[list[str]] = _URL_OPTION,
    provider: Optional[ProviderName] = _PROVIDER_OPTION,
    api_key: Optional[list[str]] = _KEY_OPTION,
    header: Optional[list[str]] = _HEADER_OPTION,
    max_seq_length: int = _CONTEXT_OPTION,
    max_tokens: Optional[int] = _MAX_TOKENS_OPTION,
    reasoning: Optional[Literal["on", "off", "auto"]] = _REASONING_OPTION,
    reasoning_effort: Optional[str] = _REASONING_EFFORT_OPTION,
    temperature: Optional[float] = _TEMPERATURE_OPTION,
    top_p: Optional[float] = _TOP_P_OPTION,
    top_k: Optional[int] = _TOP_K_OPTION,
    min_p: Optional[float] = _MIN_P_OPTION,
    repetition_penalty: Optional[float] = _REPETITION_PENALTY_OPTION,
    presence_penalty: Optional[float] = _PRESENCE_PENALTY_OPTION,
    compact_at: Optional[float] = _COMPACT_AT_OPTION,
    compact_keep: Optional[float] = _COMPACT_KEEP_OPTION,
    model_load: bool = _MODEL_LOAD_OPTION,
    launch: bool = _LAUNCH_OPTION,
    persist: bool = _PERSIST_OPTION,
    _verbose: bool = _VERBOSE_OPTION,
    mcp: Optional[list[str]] = _MCP_OPTION,
    mcp_all: bool = _MCP_ALL_OPTION,
    mcp_url: Optional[list[str]] = _MCP_URL_OPTION,
    mcp_oauth_url: Optional[list[str]] = _MCP_OAUTH_URL_OPTION,
    mcp_header: Optional[list[str]] = _MCP_HEADER_OPTION,
    mcp_stdio: Optional[list[str]] = _MCP_STDIO_OPTION,
    mcp_env: Optional[list[str]] = _MCP_ENV_OPTION,
    skill: Optional[list[str]] = _SKILL_OPTION,
    skill_set: Optional[list[str]] = _SKILL_SET_OPTION,
) -> None:
    """Point FreeHand at a local OpenAI-compatible model server and start it."""
    alias = ctx.meta.get(_ALIAS_META)
    command = ["freehand", *ctx.args]
    if not url and not provider:
        _refuse_local_only(
            model = model, max_seq_length = max_seq_length, max_tokens = max_tokens,
            reasoning = reasoning, reasoning_effort = reasoning_effort, temperature = temperature,
            top_p = top_p, top_k = top_k, min_p = min_p, repetition_penalty = repetition_penalty,
            presence_penalty = presence_penalty, compact_at = compact_at, compact_keep = compact_keep,
            api_key = api_key, header = header, model_load = model_load, persist = persist,
        )
        if any((mcp, mcp_all, mcp_url, mcp_oauth_url, mcp_header, mcp_stdio, mcp_env, skill, skill_set)):
            _fail("FreeHand needs --url or --provider for session MCP servers and skills.")
        if alias:
            _check_alias(alias)
            command = _agent_command(alias, "freehand", ctx.args)
        _run_native(alias or "freehand", {}, command, launch = launch, install_hint = _INSTALL_HINT)
        return

    if alias:
        _fail("FreeHand aliases can set their own FREEHAND_HOME. Use `agent-switch freehand` with --url or --provider.")
    if header and not launch:
        _fail("FreeHand's --header needs a live session proxy and cannot be combined with --no-launch.")
    if persist and (header or len(url or []) > 1):
        _fail("FreeHand's --persist needs a direct connection to one server without --header.")
    # FreeHand's argparse accepts abbreviated options and both --flag=value and --flag value.
    for arg, following in zip(ctx.args, [*ctx.args[1:], ""]):
        if arg == "--":
            break
        name, equals, attached = arg.partition("=")
        if name.startswith("--api-b") and "--api-base".startswith(name):
            _fail("FreeHand's --api-base cannot override the server selected by --url or --provider.")
        if name.startswith("--e") and "--effort".startswith(name) and (attached if equals else following) == "none":
            _fail("FreeHand's --effort none can conflict with saved requests. Start a new conversation with --reasoning off.")
    launcher = _require_agent_for_launch("freehand", _INSTALL_HINT, launch)
    servers = load_mcp_servers(
        mcp, should_mount_all = mcp_all, urls = mcp_url, oauth_urls = mcp_oauth_url,
        headers = mcp_header, stdios = mcp_stdio, envs = mcp_env,
    )
    skills = load_skills(skill, skill_set)
    target, headers = _resolve_target(url, provider, api_key, header, ctx = ctx, launch = launch)
    if reasoning_effort is not None and reasoning_effort not in _FREEHAND_EFFORTS:
        _fail(f"FreeHand's --reasoning-effort takes {', '.join(_FREEHAND_EFFORTS)}.")
    if reasoning == "off" or reasoning_effort == "none":
        reasoning, reasoning_effort = "off", "none"
    server_options = ServerOptions(
        reasoning = reasoning, reasoning_effort = reasoning_effort, temperature = temperature,
        top_p = top_p, top_k = top_k, min_p = min_p, repetition_penalty = repetition_penalty,
        presence_penalty = presence_penalty, carried = _ALL_REQUEST_FIELDS, provider = target.name,
    )
    proxy_models = [] if target.upstreams else None
    base, key, entry = _connect(
        model, LoadOptions(max_seq_length, model_load), target = target,
        server_options = ServerOptions() if target.upstreams else server_options,
        # FreeHand recognizes model families by the name after the last slash.
        proxy_models = proxy_models, proxy_model_separator = "/",
    )
    served_models = _get_served_models(target, key, entry["id"], proxy_models)
    windows = {served["id"]: served["context_length"] for served in served_models}
    windows[entry["id"]] = entry["context_length"]  # Keep the loaded or explicitly capped window.
    if headers:
        routes = {model_id: (target, model_id, key, window) for model_id, window in windows.items()}
        base, key = start_proxy(routes, (target, key))

    config = {
        "provider": "openai-chat",
        "api_base": f"{base}/v1",
        "model": entry["id"],
        "api_key_env": _KEY_ENV if key else None,
        "auth": "api_key" if key else "none",
    }
    if servers:
        config["mcp_servers"] = {
            name: {"_literal": True, **{k: v for k, v in spec.items() if k != "transport"}}
            for name, spec in servers.items()
        }
    providers_by_server = {upstream.server: upstream.name for upstream in target.upstreams}
    model_options = {}
    for model_id, window in windows.items():
        provider_name = providers_by_server.get(model_id.split("/", 1)[0], target.name)
        request_extra = server_options._replace(provider = provider_name).request_body()
        settings = {"context_window": window, "max_output_tokens": _agent_output_limit(window, max_tokens)}
        effort = request_extra.pop("reasoning_effort", None)
        if effort is not None:
            settings["reasoning_effort"] = effort
        if effort == "none":
            # FreeHand can fit "none" to a positive level or send the literal "none" for Qwen.
            # Ollama reads null as unset and keeps thinking on, so it needs the literal.
            request_extra["reasoning_effort"] = "none" if provider_name == "ollama" else None
            # Clear FreeHand's separate thinking switch without forcing an unsupported "disabled".
            slug = model_id.rsplit("/", 1)[-1].lower()
            if slug.startswith(("deepseek-", "kimi-k2", "glm-", "minimax-m3")):
                request_extra["thinking"] = None
        if request_extra:
            settings["request_extra"] = request_extra
        model_options[model_id] = settings
    config.update(model_options[entry["id"]])
    if target.upstreams:
        # A model with no extra fields must not inherit another provider's request.
        config.pop("request_extra", None)
    if target.upstreams or len(model_options) > 1:
        config["model_options"] = model_options
    if reasoning == "off":
        command = ["freehand", *_drop_overridden_args("freehand", ctx.args, ["--effort", "level"])]

    compaction = {}
    keep_recent_tokens = _get_compaction_keep(entry, compact_keep)
    _warn_compact_keep_ignored([entry], compact_keep)
    if keep_recent_tokens is not None:
        compaction["keep_recent_tokens"] = keep_recent_tokens
    if compact_at is not None:
        if entry.get("is_window_assumed"):
            _echo_verbose("Warning: --compact-at needs a known window or --context-length for FreeHand.", err = True)
        else:
            compaction["enabled"] = True
            for model_id, window in windows.items():
                threshold = max(1, int(window * compact_at))
                budget = {"threshold_tokens": threshold, "reserve_tokens": window - threshold}
                if model_id == entry["id"]:
                    compaction.update(budget)
                else:
                    compaction.setdefault("model_overrides", {})[f"openai-chat/{model_id}"] = budget
    if compaction:
        config["compaction"] = compaction
    # A resumed session keeps its API address. Scope saved sessions and their key to that server.
    profile = "freehand"
    if persist or not launch:
        profile += "-" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]
    with _session_config(profile, launch, persist = persist) as home:
        executable = [launcher or command[0]]
        with _locked_file(home / "config.lock"):
            _write_freehand_profile(home, config)
            write_skills(home / "skills", skills, should_copy = bool(_wsl_windows_executable(executable)))
        env = {"FREEHAND_HOME": _agent_config_path(home, executable)}
        if key:
            env[_KEY_ENV] = key
        _run(base, entry, env, command, launch = launch, install_hint = _INSTALL_HINT)
