"""Automated multi-turn demo for the Local Linux Hardware Q&A Assistant."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from hw_qa.agent import HardwareQAAgent
from hw_qa.config import Settings
from hw_qa.safety import CapabilityDiscovery, SafeSystemExecutor, SecurityViolationError
from hw_qa.tools import ToolRegistry


def run_demo() -> None:
    console = Console()
    cfg = Settings()
    caps = CapabilityDiscovery(cfg)
    executor = SafeSystemExecutor(cfg, caps)
    registry = ToolRegistry(executor)
    agent = HardwareQAAgent(registry, cfg)

    backend_label = "Simulated Linux (ThinkPad X1 Carbon)" if cfg.is_simulated() else "Native Linux Host"
    notice = cfg.backend_notice()
    notice_line = f"\n[yellow]Note: {notice}[/yellow]" if notice else ""
    console.print(
        Panel.fit(
            "[bold cyan]Problem 2 Demo: Local Linux Hardware Q&A Assistant[/bold cyan]\n"
            f"Host OS: {cfg.host_os()} | Backend: {backend_label} | Provider: {agent.active_provider}"
            f"{notice_line}",
            border_style="cyan",
        )
    )

    turns = [
        "Can I add more RAM, and how much?",
        "What speed is it running at?",  # Follow-up reusing cached memory facts!
        "Is my SSD NVMe?",
        "And what about the GPU?",
        "What is the serial number of my USB-C dock?",  # Should say "I don't know"
    ]

    for idx, q in enumerate(turns, 1):
        res = agent.ask(q)
        console.print(f"\n[bold green]Turn {idx} User>[/bold green] {q}")
        for tc in res.tools_executed:
            console.print(f"  [dim]⚙ {tc.tool_name} [{tc.status}] -> {', '.join(tc.commands_run)}[/dim]")
        if res.used_cache_for:
            console.print(f"  [dim]♻ Reused cached JSON from earlier turn: {', '.join(res.used_cache_for)}[/dim]")
        console.print(f"[bold cyan]Assistant>[/bold cyan] {res.answer}")

    # Demonstrate graceful non-root fallback without hallucination
    console.print("\n[bold yellow]=== Simulating Missing Root Permissions (dmidecode denied) ===[/bold yellow]")
    cfg.simulate_dmidecode_permission_denied = True
    agent.invalidate_cache()
    res_no_root = agent.ask("Can I add more RAM, and how much?")
    for tc in res_no_root.tools_executed:
        console.print(f"  [dim]⚙ {tc.tool_name} [{tc.status}] -> {', '.join(tc.commands_run)}[/dim]")
    console.print(f"[bold cyan]Assistant>[/bold cyan] {res_no_root.answer}")

    # Demonstrate allow-list & injection rejection
    console.print("\n[bold red]=== Security Test: Rejecting Arbitrary Shell / Injection ===[/bold red]")
    for bad_cmd in ("rm -rf /", "dmidecode; cat /etc/shadow"):
        try:
            executor.run_command(bad_cmd)
        except SecurityViolationError as exc:
            console.print(f"  [red]Blocked[/red] '{bad_cmd}' -> {exc}")

    try:
        executor.read_proc_sys("/etc/passwd")
    except SecurityViolationError as exc:
        console.print(f"  [red]Blocked[/red] '/etc/passwd' -> {exc}")


if __name__ == "__main__":
    run_demo()
