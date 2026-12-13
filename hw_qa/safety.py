"""Security-first command allow-list, capability discovery, and safe OS execution."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hw_qa.config import Settings
from hw_qa.fixtures import SIMULATED_COMMAND_OUTPUTS, SIMULATED_PROC_SYS_FILES


SHELL_META_CHARS = set(";|&$`><\\!\n\r'\"(){}*?~")
SAFE_SCALAR_RE = re.compile(r"^[a-zA-Z0-9._-]{1,32}$")


class SecurityViolationError(ValueError):
    """Raised on unauthorized tool names, shell injection attempts, or unsafe paths."""


@dataclass(frozen=True)
class CommandSpec:
    """Static definition of an allow-listed read-only system command."""

    command_id: str
    binary: str
    fixed_args: tuple[str, ...]
    requires_root: bool = False
    description: str = ""


# Strict allow-list: LLM never constructs shell strings; only fixed command_ids exist.
ALLOW_LISTED_COMMANDS: dict[str, CommandSpec] = {
    "lscpu": CommandSpec(
        command_id="lscpu",
        binary="lscpu",
        fixed_args=(),
        description="Read CPU architecture, cores, threads, and caches",
    ),
    "lsblk": CommandSpec(
        command_id="lsblk",
        binary="lsblk",
        fixed_args=("-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"),
        description="List block storage devices in JSON",
    ),
    "free": CommandSpec(
        command_id="free",
        binary="free",
        fixed_args=("-b",),
        description="Read RAM and swap usage in bytes",
    ),
    "lspci": CommandSpec(
        command_id="lspci",
        binary="lspci",
        fixed_args=("-vmm",),
        description="Inspect PCI devices including GPUs and NVMe controllers",
    ),
    "dmidecode_memory": CommandSpec(
        command_id="dmidecode_memory",
        binary="dmidecode",
        fixed_args=("-t", "memory"),
        requires_root=True,
        description="Inspect SMBIOS physical memory slots and max board capacity",
    ),
    "dmidecode_system": CommandSpec(
        command_id="dmidecode_system",
        binary="dmidecode",
        fixed_args=("-t", "system"),
        requires_root=True,
        description="Inspect SMBIOS system vendor and product details",
    ),
    "nvidia_smi": CommandSpec(
        command_id="nvidia_smi",
        binary="nvidia-smi",
        fixed_args=("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        description="Read NVIDIA GPU name, VRAM, and driver version",
    ),
}

# Strict read-only /proc and /sys allow-list (prevents arbitrary file reads or traversal)
SAFE_PROC_SYS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "/proc/meminfo",
        "/proc/cpuinfo",
        "/sys/class/dmi/id/sys_vendor",
        "/sys/class/dmi/id/product_name",
        "/sys/class/dmi/id/product_version",
        "/sys/class/dmi/id/bios_version",
        "/sys/class/power_supply/BAT0/status",
        "/sys/class/power_supply/BAT0/capacity",
        "/sys/class/power_supply/BAT0/cycle_count",
        "/sys/class/power_supply/BAT0/energy_full",
        "/sys/class/power_supply/BAT0/energy_full_design",
    }
)


@dataclass
class ExecutionResult:
    command_id: str
    command_display: str
    status: Literal["OK", "PERMISSION_DENIED", "TOOL_MISSING", "TIMEOUT", "ERROR"]
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    simulated: bool = False


def validate_scalar_param(value: str | None, field_name: str = "filter") -> str | None:
    """Validate optional scalar filter inputs against shell metacharacters and regex."""
    if value is None:
        return None
    if any(ch in SHELL_META_CHARS for ch in value) or ".." in value:
        raise SecurityViolationError(f"Unsafe characters rejected in '{field_name}': {value!r}")
    if not SAFE_SCALAR_RE.match(value):
        raise SecurityViolationError(f"Invalid format for '{field_name}': {value!r}")
    return value


def validate_safe_proc_sys_path(raw_path: str) -> Path:
    """Ensure read path is strictly allow-listed and inside /proc or /sys."""
    if any(ch in SHELL_META_CHARS for ch in raw_path) or ".." in raw_path:
        raise SecurityViolationError(f"Unsafe path rejected: {raw_path!r}")
    if raw_path not in SAFE_PROC_SYS_ALLOWLIST:
        raise SecurityViolationError(f"Path not in read-only allow-list: {raw_path!r}")
    return Path(raw_path)


class CapabilityDiscovery:
    """Discovers available CLI tools and readable /proc or /sys nodes at startup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.available_commands: dict[str, str] = {}
        self.available_proc_sys: set[str] = set()
        self.refresh()

    def refresh(self) -> None:
        self.available_commands.clear()
        self.available_proc_sys.clear()

        if self.settings.is_simulated():
            for cid, spec in ALLOW_LISTED_COMMANDS.items():
                if cid in SIMULATED_COMMAND_OUTPUTS:
                    self.available_commands[cid] = f"/usr/bin/{spec.binary} (simulated)"
            self.available_proc_sys.update(SIMULATED_PROC_SYS_FILES.keys())
            return

        for cid, spec in ALLOW_LISTED_COMMANDS.items():
            resolved = shutil.which(spec.binary)
            if resolved:
                self.available_commands[cid] = resolved

        for p_str in SAFE_PROC_SYS_ALLOWLIST:
            if Path(p_str).is_file():
                self.available_proc_sys.add(p_str)


class SafeSystemExecutor:
    """Executes only allow-listed read-only commands (shell=False) and safe /proc,/sys reads."""

    def __init__(self, settings: Settings, capabilities: CapabilityDiscovery | None = None) -> None:
        self.settings = settings
        self.capabilities = capabilities or CapabilityDiscovery(settings)

    def run_command(self, command_id: str) -> ExecutionResult:
        if command_id not in ALLOW_LISTED_COMMANDS:
            raise SecurityViolationError(f"Unauthorized command rejected by allow-list: {command_id!r}")

        spec = ALLOW_LISTED_COMMANDS[command_id]
        start = time.perf_counter()

        if self.settings.is_simulated():
            elapsed = (time.perf_counter() - start) * 1000
            if spec.requires_root and (
                not self.settings.allow_sudo_dmidecode or self.settings.simulate_dmidecode_permission_denied
            ):
                return ExecutionResult(
                    command_id=command_id,
                    command_display=f"sudo -n /usr/sbin/{spec.binary} {' '.join(spec.fixed_args)}",
                    status="PERMISSION_DENIED",
                    stderr="sudo: a password is required (non-interactive sudo -n denied)",
                    duration_ms=round(elapsed, 2),
                    simulated=True,
                )
            if command_id not in SIMULATED_COMMAND_OUTPUTS:
                return ExecutionResult(
                    command_id=command_id,
                    command_display=spec.binary,
                    status="TOOL_MISSING",
                    stderr=f"{spec.binary} not installed on host",
                    duration_ms=round(elapsed, 2),
                    simulated=True,
                )
            prefix = "sudo -n " if spec.requires_root else ""
            return ExecutionResult(
                command_id=command_id,
                command_display=f"{prefix}{spec.binary} {' '.join(spec.fixed_args)}".strip(),
                status="OK",
                stdout=SIMULATED_COMMAND_OUTPUTS[command_id],
                duration_ms=round(elapsed, 2),
                simulated=True,
            )

        # Real Linux execution path
        binary_path = shutil.which(spec.binary)
        if not binary_path:
            return ExecutionResult(
                command_id=command_id,
                command_display=spec.binary,
                status="TOOL_MISSING",
                stderr=f"Binary '{spec.binary}' not found in PATH",
            )

        argv = [binary_path, *spec.fixed_args]
        if spec.requires_root:
            if not self.settings.allow_sudo_dmidecode:
                return ExecutionResult(
                    command_id=command_id,
                    command_display=f"{binary_path} {' '.join(spec.fixed_args)}",
                    status="PERMISSION_DENIED",
                    stderr="Root-privileged dmidecode disabled by configuration",
                )
            sudo_path = shutil.which("sudo")
            if not sudo_path:
                return ExecutionResult(
                    command_id=command_id,
                    command_display=f"{binary_path} {' '.join(spec.fixed_args)}",
                    status="PERMISSION_DENIED",
                    stderr="sudo not found and process is not running as root",
                )
            # Non-interactive sudo -n ensures CLI never blocks on a password prompt
            argv = [sudo_path, "-n", *argv]

        display = " ".join(argv)
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.settings.command_timeout_seconds,
            )
            elapsed = (time.perf_counter() - start) * 1000
            if proc.returncode == 0:
                return ExecutionResult(
                    command_id=command_id,
                    command_display=display,
                    status="OK",
                    stdout=proc.stdout,
                    duration_ms=round(elapsed, 2),
                )
            err_lower = proc.stderr.lower()
            if spec.requires_root and ("password" in err_lower or "permission" in err_lower or "not allowed" in err_lower):
                return ExecutionResult(
                    command_id=command_id,
                    command_display=display,
                    status="PERMISSION_DENIED",
                    stderr=proc.stderr.strip(),
                    duration_ms=round(elapsed, 2),
                )
            return ExecutionResult(
                command_id=command_id,
                command_display=display,
                status="ERROR",
                stderr=proc.stderr.strip(),
                duration_ms=round(elapsed, 2),
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                command_id=command_id,
                command_display=display,
                status="TIMEOUT",
                stderr=f"Command timed out after {self.settings.command_timeout_seconds}s",
            )

    def read_proc_sys(self, path_str: str) -> str | None:
        safe_path = validate_safe_proc_sys_path(path_str)
        if self.settings.is_simulated():
            return SIMULATED_PROC_SYS_FILES.get(path_str)

        resolved = safe_path.resolve()
        if not (resolved.is_relative_to(Path("/proc")) or resolved.is_relative_to(Path("/sys"))):
            raise SecurityViolationError(f"Path traversal outside /proc or /sys blocked: {resolved}")
        if not resolved.is_file():
            return None
        try:
            return resolved.read_text(encoding="utf-8", errors="replace")
        except PermissionError:
            return None
