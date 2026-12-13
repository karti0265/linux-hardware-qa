"""Dynamic tool registry exposing only verified allow-listed hardware inspection tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field

from hw_qa.parsers import (
    parse_battery_info,
    parse_block_devices,
    parse_cpu_info,
    parse_dmi_memory,
    parse_gpu_info,
    parse_memory_summary,
    parse_system_board,
)
from hw_qa.safety import (
    CapabilityDiscovery,
    SafeSystemExecutor,
    SecurityViolationError,
    validate_scalar_param,
)


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    required_any_commands: tuple[str, ...]
    required_any_paths: tuple[str, ...] = ()
    handler: Callable[[dict[str, Any]], "ToolExecutionOutput"] | None = None


class ToolExecutionOutput(BaseModel):
    tool_name: str
    status: str  # OK | PARTIAL | PERMISSION_DENIED | TOOL_MISSING
    commands_run: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class ToolRegistry:
    """Registers only available tools based on host CapabilityDiscovery."""

    def __init__(self, executor: SafeSystemExecutor) -> None:
        self.executor = executor
        self.caps: CapabilityDiscovery = executor.capabilities
        self._tools: dict[str, ToolDefinition] = {}
        self._register_tools()

    def _is_supported(self, tdef: ToolDefinition) -> bool:
        has_cmd = any(c in self.caps.available_commands for c in tdef.required_any_commands)
        has_path = any(p in self.caps.available_proc_sys for p in tdef.required_any_paths)
        return has_cmd or has_path

    def _register_tools(self) -> None:
        candidates = [
            ToolDefinition(
                name="get_cpu_info",
                description="Get CPU model, architecture, physical cores, logical threads, max clock speed, and cache sizes.",
                parameters_schema={"type": "object", "properties": {}, "required": []},
                required_any_commands=("lscpu",),
                handler=self._run_get_cpu_info,
            ),
            ToolDefinition(
                name="get_memory_summary",
                description="Get installed RAM total, used, available, and swap capacity.",
                parameters_schema={"type": "object", "properties": {}, "required": []},
                required_any_commands=("free",),
                required_any_paths=("/proc/meminfo",),
                handler=self._run_get_memory_summary,
            ),
            ToolDefinition(
                name="get_memory_upgrade_info",
                description="Get physical RAM DIMM slots (used vs free), memory type/speed, and maximum board-supported RAM capacity.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "include_empty_slots": {
                            "type": "boolean",
                            "description": "Whether to list empty slots in the response.",
                        }
                    },
                    "required": [],
                },
                required_any_commands=("dmidecode_memory", "free"),
                required_any_paths=("/proc/meminfo",),
                handler=self._run_get_memory_upgrade_info,
            ),
            ToolDefinition(
                name="get_storage_devices",
                description="Get physical disks, sizes, models, mountpoints, and whether each drive is NVMe SSD, SATA SSD, or HDD.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "device_filter": {
                            "type": "string",
                            "description": "Optional device name prefix filter (alphanumeric/underscore/dash, e.g. nvme0n1).",
                        }
                    },
                    "required": [],
                },
                required_any_commands=("lsblk",),
                handler=self._run_get_storage_devices,
            ),
            ToolDefinition(
                name="get_gpu_info",
                description="Get graphics/GPU hardware details (integrated or discrete vendor, model, PCI slot, and VRAM if NVIDIA).",
                parameters_schema={"type": "object", "properties": {}, "required": []},
                required_any_commands=("lspci", "nvidia_smi"),
                handler=self._run_get_gpu_info,
            ),
            ToolDefinition(
                name="get_battery_health",
                description="Get laptop battery charge status, percentage, cycle count, and wear health percentage.",
                parameters_schema={"type": "object", "properties": {}, "required": []},
                required_any_commands=(),
                required_any_paths=("/sys/class/power_supply/BAT0/capacity", "/sys/class/power_supply/BAT0/status"),
                handler=self._run_get_battery_health,
            ),
            ToolDefinition(
                name="get_system_info",
                description="Get laptop manufacturer, model name/version, and BIOS version.",
                parameters_schema={"type": "object", "properties": {}, "required": []},
                required_any_commands=("dmidecode_system",),
                required_any_paths=("/sys/class/dmi/id/sys_vendor", "/sys/class/dmi/id/product_version"),
                handler=self._run_get_system_info,
            ),
        ]

        self._tools.clear()
        for tdef in candidates:
            if self._is_supported(tdef):
                self._tools[tdef.name] = tdef

    def list_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_schema,
                },
            }
            for t in self._tools.values()
        ]

    def to_gemini_declarations(self) -> list[dict[str, Any]]:
        decls = []
        for t in self._tools.values():
            params = dict(t.parameters_schema)
            props = {}
            for k, v in params.get("properties", {}).items():
                props[k] = {
                    "type": str(v.get("type", "string")).upper(),
                    "description": v.get("description", ""),
                }
            decl: dict[str, Any] = {
                "name": t.name,
                "description": t.description,
            }
            if props:
                decl["parameters"] = {
                    "type": "OBJECT",
                    "properties": props,
                    "required": params.get("required", []),
                }
            decls.append(decl)
        return decls

    def execute_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> ToolExecutionOutput:
        if tool_name not in self._tools:
            raise SecurityViolationError(f"Tool '{tool_name}' is not in the active allow-listed registry")
        args = arguments or {}
        tdef = self._tools[tool_name]
        assert tdef.handler is not None
        return tdef.handler(args)

    # --- Tool Handlers ---

    def _run_get_cpu_info(self, _: dict[str, Any]) -> ToolExecutionOutput:
        res = self.executor.run_command("lscpu")
        if res.status != "OK":
            return ToolExecutionOutput(
                tool_name="get_cpu_info",
                status=res.status,
                commands_run=[res.command_display],
                duration_ms=res.duration_ms,
                limitations=[res.stderr or "lscpu unavailable"],
            )
        parsed = parse_cpu_info(res.stdout)
        return ToolExecutionOutput(
            tool_name="get_cpu_info",
            status="OK",
            commands_run=[res.command_display],
            duration_ms=res.duration_ms,
            data=parsed.model_dump(),
        )

    def _run_get_memory_summary(self, _: dict[str, Any]) -> ToolExecutionOutput:
        cmds: list[str] = []
        free_res = self.executor.run_command("free")
        cmds.append(free_res.command_display)
        if free_res.status == "OK":
            parsed = parse_memory_summary(free_stdout=free_res.stdout)
            return ToolExecutionOutput(
                tool_name="get_memory_summary",
                status="OK",
                commands_run=cmds,
                duration_ms=free_res.duration_ms,
                data=parsed.model_dump(),
            )
        meminfo = self.executor.read_proc_sys("/proc/meminfo")
        if meminfo:
            parsed = parse_memory_summary(proc_meminfo=meminfo)
            return ToolExecutionOutput(
                tool_name="get_memory_summary",
                status="OK",
                commands_run=[*cmds, "read /proc/meminfo"],
                duration_ms=free_res.duration_ms,
                data=parsed.model_dump(),
            )
        return ToolExecutionOutput(
            tool_name="get_memory_summary",
            status=free_res.status,
            commands_run=cmds,
            limitations=["Could not read RAM summary from free or /proc/meminfo"],
        )

    def _run_get_memory_upgrade_info(self, args: dict[str, Any]) -> ToolExecutionOutput:
        include_empty = bool(args.get("include_empty_slots", True))
        cmds: list[str] = []
        limitations: list[str] = []

        dmi_res = self.executor.run_command("dmidecode_memory")
        cmds.append(dmi_res.command_display)

        if dmi_res.status == "OK":
            parsed = parse_dmi_memory(dmi_res.stdout)
            if not include_empty:
                parsed.slots = [s for s in parsed.slots if s.installed]
            return ToolExecutionOutput(
                tool_name="get_memory_upgrade_info",
                status="OK",
                commands_run=cmds,
                duration_ms=dmi_res.duration_ms,
                data=parsed.model_dump(),
            )

        # Safe non-root fallback: report installed RAM from /proc/meminfo without guessing slots/max capacity
        meminfo = self.executor.read_proc_sys("/proc/meminfo")
        if meminfo:
            summary = parse_memory_summary(proc_meminfo=meminfo)
            cmds.append("read /proc/meminfo")
            limitations.append(
                f"Root privilege required for dmidecode -t memory ({dmi_res.status}); "
                "physical slot count, free slots, and maximum motherboard capacity are unavailable."
            )
            return ToolExecutionOutput(
                tool_name="get_memory_upgrade_info",
                status="PARTIAL",
                commands_run=cmds,
                duration_ms=dmi_res.duration_ms,
                data={
                    "installed_total_gb": summary.total_gb,
                    "maximum_capacity_gb": None,
                    "total_slots": None,
                    "used_slots": None,
                    "free_slots": None,
                    "upgradable_headroom_gb": None,
                    "max_per_slot_gb": None,
                    "slots": [],
                },
                limitations=limitations,
            )

        return ToolExecutionOutput(
            tool_name="get_memory_upgrade_info",
            status=dmi_res.status,
            commands_run=cmds,
            duration_ms=dmi_res.duration_ms,
            limitations=[dmi_res.stderr or "Unable to inspect memory upgrade topology"],
        )

    def _run_get_storage_devices(self, args: dict[str, Any]) -> ToolExecutionOutput:
        device_filter = validate_scalar_param(args.get("device_filter"), "device_filter")
        res = self.executor.run_command("lsblk")
        if res.status != "OK":
            return ToolExecutionOutput(
                tool_name="get_storage_devices",
                status=res.status,
                commands_run=[res.command_display],
                duration_ms=res.duration_ms,
                limitations=[res.stderr or "lsblk unavailable"],
            )
        devices = parse_block_devices(res.stdout)
        if device_filter:
            devices = [d for d in devices if device_filter.lower() in d.name.lower()]
        return ToolExecutionOutput(
            tool_name="get_storage_devices",
            status="OK",
            commands_run=[res.command_display],
            duration_ms=res.duration_ms,
            data={"devices": [d.model_dump() for d in devices]},
        )

    def _run_get_gpu_info(self, _: dict[str, Any]) -> ToolExecutionOutput:
        cmds: list[str] = []
        lspci_res = self.executor.run_command("lspci")
        cmds.append(lspci_res.command_display)

        nvidia_stdout: str | None = None
        if "nvidia_smi" in self.caps.available_commands:
            nv_res = self.executor.run_command("nvidia_smi")
            cmds.append(nv_res.command_display)
            if nv_res.status == "OK":
                nvidia_stdout = nv_res.stdout

        if lspci_res.status != "OK":
            return ToolExecutionOutput(
                tool_name="get_gpu_info",
                status=lspci_res.status,
                commands_run=cmds,
                duration_ms=lspci_res.duration_ms,
                limitations=[lspci_res.stderr or "lspci unavailable"],
            )
        gpus = parse_gpu_info(lspci_res.stdout, nvidia_smi_stdout=nvidia_stdout)
        return ToolExecutionOutput(
            tool_name="get_gpu_info",
            status="OK",
            commands_run=cmds,
            duration_ms=lspci_res.duration_ms,
            data={"gpus": [g.model_dump() for g in gpus]},
        )

    def _run_get_battery_health(self, _: dict[str, Any]) -> ToolExecutionOutput:
        paths = (
            "/sys/class/power_supply/BAT0/status",
            "/sys/class/power_supply/BAT0/capacity",
            "/sys/class/power_supply/BAT0/cycle_count",
            "/sys/class/power_supply/BAT0/energy_full",
            "/sys/class/power_supply/BAT0/energy_full_design",
        )
        data = {p: self.executor.read_proc_sys(p) for p in paths}
        parsed = parse_battery_info(data)
        return ToolExecutionOutput(
            tool_name="get_battery_health",
            status="OK",
            commands_run=["read /sys/class/power_supply/BAT0/*"],
            data=parsed.model_dump(),
        )

    def _run_get_system_info(self, _: dict[str, Any]) -> ToolExecutionOutput:
        paths = (
            "/sys/class/dmi/id/sys_vendor",
            "/sys/class/dmi/id/product_name",
            "/sys/class/dmi/id/product_version",
            "/sys/class/dmi/id/bios_version",
        )
        sysfs = {p: self.executor.read_proc_sys(p) for p in paths}
        cmds = ["read /sys/class/dmi/id/*"]
        dmi_stdout: str | None = None
        if not (sysfs.get("/sys/class/dmi/id/sys_vendor") and sysfs.get("/sys/class/dmi/id/product_version")):
            dmi_res = self.executor.run_command("dmidecode_system")
            cmds.append(dmi_res.command_display)
            if dmi_res.status == "OK":
                dmi_stdout = dmi_res.stdout
        parsed = parse_system_board(sysfs, dmi_stdout)
        return ToolExecutionOutput(
            tool_name="get_system_info",
            status="OK",
            commands_run=cmds,
            data=parsed.model_dump(),
        )
