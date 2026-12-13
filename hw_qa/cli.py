"""Interactive Rich CLI chat interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hw_qa.agent import HardwareQAAgent
from hw_qa.config import Settings
from hw_qa.safety import CapabilityDiscovery, SafeSystemExecutor
from hw_qa.tools import ToolRegistry


def print_startup_banner(console: Console, agent: HardwareQAAgent, settings: Settings) -> None:
    mode = "Simulated Linux (ThinkPad X1 Carbon fixture)" if settings.is_simulated() else "Native Linux Host"
    privacy = "Strict Local Only (cloud blocked)" if settings.privacy_strict_local else "Standard"
    tools = ", ".join(agent.registry.list_tool_names())
    notice = settings.backend_notice()
    notice_line = f"\n[bold yellow]Notice: {notice}[/bold yellow]" if notice else ""
    console.print(
        Panel.fit(
            f"[bold cyan]Local Linux Hardware Q&A Assistant[/bold cyan]\n"
            f"Host OS: [magenta]{settings.host_os()}[/magenta] | Backend: [green]{mode}[/green] | "
            f"LLM: [yellow]{agent.active_provider}[/yellow] | Privacy: {privacy}"
            f"{notice_line}\n"
            f"Active Tools: [dim]{tools}[/dim]\n"
            f"Commands: [bold]/tools[/bold], [bold]/debug[/bold] (toggle command trace), "
            f"[bold]/simulate-no-root[/bold] (toggle dmidecode denial), [bold]/reset[/bold], [bold]/exit[/bold]",
            border_style="cyan",
        )
    )


def print_tools_table(console: Console, registry: ToolRegistry) -> None:
    table = Table(title="Discovered Allow-Listed Tools")
    table.add_column("Tool Name", style="cyan")
    table.add_column("Binary / Source", style="green")
    for name in registry.list_tool_names():
        table.add_row(name, "allow-listed & verified")
    console.print(table)


def run_chat(settings: Settings, debug: bool = True) -> None:
    console = Console()
    caps = CapabilityDiscovery(settings)
    executor = SafeSystemExecutor(settings, caps)
    registry = ToolRegistry(executor)
    agent = HardwareQAAgent(registry, settings)

    print_startup_banner(console, agent, settings)

    while True:
        try:
            user_input = console.input("\n[bold green]You>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit", "exit", "quit"):
            console.print("Bye!")
            break
        if user_input == "/reset":
            agent.reset_session()
            console.print("[dim]Session history and hardware cache cleared.[/dim]")
            continue
        if user_input == "/tools":
            print_tools_table(console, registry)
            continue
        if user_input == "/debug":
            debug = not debug
            console.print(f"[dim]Tool execution trace: {'ON' if debug else 'OFF'}[/dim]")
            continue
        if user_input == "/simulate-no-root":
            settings.simulate_dmidecode_permission_denied = not settings.simulate_dmidecode_permission_denied
            agent.invalidate_cache()
            state = "DENIED (non-root fallback)" if settings.simulate_dmidecode_permission_denied else "ALLOWED (scoped sudo)"
            console.print(f"[yellow]dmidecode root privilege mode -> {state}[/yellow]")
            continue

        result = agent.ask(user_input)
        if debug and (result.tools_executed or result.used_cache_for):
            for tc in result.tools_executed:
                cmds = ", ".join(tc.commands_run)
                console.print(
                    f"  [dim]⚙ {tc.tool_name} [{tc.status}] ({tc.duration_ms}ms) -> {cmds}[/dim]"
                )
            if result.used_cache_for:
                console.print(f"  [dim]♻ Reused cached facts: {', '.join(result.used_cache_for)}[/dim]")

        console.print(f"[bold cyan]Assistant>[/bold cyan] {result.answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Linux Hardware Q&A Assistant CLI")
    parser.add_argument("--simulated", action="store_true", help="Force simulated Linux hardware fixture")
    parser.add_argument("--strict-local", action="store_true", help="Block cloud LLMs (Ollama / offline only)")
    parser.add_argument("--no-debug", action="store_true", help="Hide tool-execution trace lines")
    args = parser.parse_args()

    cfg = Settings()
    if args.simulated:
        cfg.backend_mode = "simulated"
    if args.strict_local:
        cfg.privacy_strict_local = True

    try:
        run_chat(cfg, debug=not args.no_debug)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
