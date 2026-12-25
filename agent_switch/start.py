# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See LICENSE

"""`agent-switch <agent>` — launch a coding agent against a running model server."""

import re
from typing import Optional

import click
import typer
import typer._completion_shared as _typer_completion  # no public hook for Typer's bash setup
from typer.core import TyperGroup

from agent_switch.agents import claude, codex, dsh, freehand, omp, opencode, pi, qwen
from agent_switch.core import completion
from agent_switch.core.launch import _ALIAS_KIND_META, _ALIAS_META
from agent_switch.core.options import _PASSTHROUGH, _PassthroughCommand
from agent_switch.core.storage import _agent_switch_home

# `dsh-tui-<x>` must win over `dsh-<x>`, so the longer kinds come first; the suffix keeps the
# whole name inside the shell-safe characters _check_alias accepts.
_ALIAS_KIND = re.compile(r"(dsh-tui|dsh|claude|codex|freehand|opencode|pi|omp|qwen)-[A-Za-z0-9._-]+")


class _AliasGroup(TyperGroup):
    """Resolve `<agent>-<x>` names to that agent's command, for the user's own shell alias."""

    def get_command(self, ctx: click.Context, name: str) -> Optional[click.Command]:
        command = super().get_command(ctx, name)
        if command is not None:
            return command
        match = _ALIAS_KIND.fullmatch(name)
        if match is None:
            return None
        # Click shares ctx.meta with the child context, so the command sees the alias it runs.
        ctx.meta[_ALIAS_META] = name
        ctx.meta[_ALIAS_KIND_META] = match.group(1)
        return super().get_command(ctx, match.group(1))


# Typer's script asks agent-switch for subcommands; `<agent>-<x>` functions and aliases live only
# in the user's shell, so the wrapper adds matching names from compgen there.
_typer_completion._completion_scripts["bash"] = _typer_completion.COMPLETION_SCRIPT_BASH + """
%(complete_func)s_with_aliases() {
    %(complete_func)s "$@"
    if [[ $COMP_CWORD -eq 1 ]]; then
        local IFS=$'\\n' name alias_re='^""" + _ALIAS_KIND.pattern + """$'
        for name in $(compgen -A function -A alias -A command -- "${COMP_WORDS[1]}"); do
            [[ $name =~ $alias_re ]] && COMPREPLY+=("$name")
        done
    fi
    return 0
}

complete -o default -F %(complete_func)s_with_aliases %(prog_name)s
"""
_typer_completion.install_bash = completion._install_bash


start_app = typer.Typer(
    help = "With --url/--provider the agent runs against that local OpenAI-compatible model "
    "server (--provider lists the supported types) with a throwaway, session-only "
    "configuration; without them it runs natively, on its own model, login and config, and only "
    "the shared flags (MCP mounting, --yolo) are added. Either way your own agent config is not "
    "modified unless you ask for it with claude's --global-project-plans. Repeat --url to put "
    "several model servers behind one session proxy; see "
    "<agent> --help. "
    "A name like claude-<x>, codex-<x>, freehand-<x>, opencode-<x>, pi-<x>, omp-<x>, qwen-<x>, dsh-<x> or dsh-tui-<x> "
    "runs your own bash function, alias or script of that name as that agent, through `bash -ic`.",
    no_args_is_help = True,
    context_settings = {"help_option_names": ["-h", "--help"]},
    cls = _AliasGroup,
)


# No docstring, so the Typer(help = ...) text above stays the root help.
@start_app.callback()
def _root(
    uninstall_completion: bool = typer.Option(
        False,
        "--uninstall-completion",
        is_eager = True,
        expose_value = False,
        callback = completion._uninstall_completion,
        help = "Remove the bash completion that --install-completion added.",
    ),
) -> None:
    pass


# Each \n\n-separated section is "title\nbody"; _PassthroughCommand.format_help draws it as an
# option-style panel. Body lines keep their newlines and indentation and stay within 76 columns,
# the panel's inner width at 80. Rich markup tags only start lowercase/#//@, so the [NAME:]
# metavars below are never read as markup. Leading `| a | b` lines become a table, the first one
# its header.
_MCP_EPILOG = (
    "Native launch\n"
    "Without --url/--provider the agent runs on its own model, login and config;\n"
    "only the MCP flags and --yolo apply, and mounted servers add to its own.\n\n"
    "Several model servers\n"
    "--url NAME:URL                    one per server (NAME: host-port)\n"
    "--api-key SERVER:KEY              a key for that server, remembered\n"
    "--header [SERVER:]NAME=VALUE      a header for one server, or for all\n"
    "--model NAME:ID                   pick a model by its server prefix\n"
    "Two or more --url start a session proxy and rename every model id to\n"
    "NAME:ID; --no-launch and --provider need a single --url.\n\n"
    "Agent arguments\n"
    "Before -- only agent-switch's own options and a positional model are taken;\n"
    "after it everything goes to the agent unchanged, except a flag agent-switch\n"
    "also sends, which is dropped there (with a note on stderr).\n\n"
    "MCP servers\n"
    f"Registry: {_agent_switch_home() / 'mcp.json'}, in the .mcp.json shape.\n"
    "--mcp NAME / --mcp-all mount its entries; --mcp-url, --mcp-oauth-url\n"
    "and --mcp-stdio mount one-off servers, named by NAME: for --mcp-header\n"
    "and --mcp-env. With --url/--provider they replace the agent's own.\n\n"
    "Context window\n"
    "| --context-length | window the agent gets\n"
    "| unset, -1 | the server's (250,000 with a warning if none)\n"
    "| N | N; Ollama and LM Studio load at N, others need >= N\n"
    "| 0 | refused\n\n"
    "Auto-compaction\n"
    "| agent | without --compact-at\n"
    "| claude | at 90% of the window minus the reply reserve\n"
    "| opencode | keeps max(window/10, 8,192) free, up to reply cap\n"
    "| dsh-tui, dst | its agent presets; --compact-at is refused\n"
    "| other agents | the agent's own default\n"
    "--compact-at R compacts at R of the window (claude: minus the reply\n"
    "reserve); R is 0.5-0.95, and dsh uses it only with --profile headless.\n\n"
    "Reply length\n"
    "| agent | --max-tokens N | unset\n"
    "| claude, codex | not available | the agent's own limit\n"
    "| other agents | N, cap window/2 | min(window/4, 32,000)\n"
    "window = --context-length, else the server's (250,000 if none)\n\n"
    "Examples\n"
    "agent-switch claude --mcp context7\n"
    "agent-switch codex --yolo -- --search\n"
    "agent-switch claude --mcp-url tools:http://127.0.0.1:8931/mcp\n"
    "agent-switch opencode --url a:http://127.0.0.1:11434 \\\n"
    "  --url b:https://gw.example/v1 --api-key b:KEY --model b:qwen3:8b"
)

# claude only: the one flag that edits the agent's own config instead of a session's.
_CLAUDE_GLOBAL_PLANS_EPILOG = (
    "Global plans\n"
    "--global-project-plans edits claude's own settings.json and exits without\n"
    'launching: it sets "plansDirectory": ".tmp", so claude saves plans in\n'
    "<project>/.tmp on every run, also when started without agent-switch.\n"
    "File: $CLAUDE_CONFIG_DIR or ~/.claude; claude-<x> uses ~/.claude-<x>.\n"
    "Undo: --no-global-project-plans removes that key again."
)

# Registration order is the --help order; the old dsh decorators applied bottom-up (dsh, dsh-tui, dst).
start_app.command(
    "claude",
    cls = _PassthroughCommand,
    context_settings = _PASSTHROUGH,
    epilog = f"{_MCP_EPILOG}\n\n{_CLAUDE_GLOBAL_PLANS_EPILOG}",
)(claude.claude)
start_app.command(
    "codex", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(codex.codex)
start_app.command(
    "opencode", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(opencode.opencode)
start_app.command(
    "pi", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(pi.pi)
start_app.command(
    "omp", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(omp.omp)
start_app.command(
    "dsh", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(dsh.dsh)
start_app.command(
    "dsh-tui",
    cls = _PassthroughCommand,
    context_settings = _PASSTHROUGH,
    epilog = _MCP_EPILOG,
    help = "Point the DeepSeek Harness TUI (dsh-tui) at a local model server and start it.",
)(dsh.dsh)
start_app.command(
    "dst",
    cls = _PassthroughCommand,
    context_settings = _PASSTHROUGH,
    epilog = _MCP_EPILOG,
    help = "Alias of dsh-tui.",
)(dsh.dsh)
start_app.command(
    "qwen", cls = _PassthroughCommand, context_settings = _PASSTHROUGH, epilog = _MCP_EPILOG
)(qwen.qwen)
start_app.command(
    "freehand", cls = _PassthroughCommand, context_settings = _PASSTHROUGH,
    epilog = (
        "FreeHand session\n"
        "With --url or --provider, mount MCP servers and skills in an isolated\n"
        "FreeHand profile. Use --persist with one direct server to retain sessions.\n"
        "--compact-at enables summaries at a fraction of the model window.\n"
        "--compact-keep sets retention for new conversations. Pass 0 to use\n"
        "FreeHand's 20,000-token default. Resumed conversations keep their setting.\n"
        "FreeHand does not support --yolo or --as-subagent.\n"
        "Without a server, FreeHand and freehand-<x> aliases use their own settings.\n"
        "Pass FreeHand arguments after --, for example -- -p 'Summarize this repository'."
    ),
)(freehand.freehand)
