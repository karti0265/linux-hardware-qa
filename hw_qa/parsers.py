"""Deterministic parsers normalizing Linux CLI and /proc,/sys outputs into Pydantic schemas."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field


class CpuInfo(BaseModel):
    architecture: Optional[str] = None
    vendor_id: Optional[str] = None
    model_name: Optional[str] = None
    logical_cpus: Optional[int] = None
    physical_cores: Optional[int] = None
    sockets: Optional[int] = None
    threads_per_core: Optional[int] = None
    max_mhz: Optional[float] = None
    l3_cache: Optional[str] = None
    virtualization: Optional[str] = None


class MemorySummary(BaseModel):
    total_gb: float
    used_gb: float
    available_gb: float
    swap_total_gb: float = 0.0
    source: str


class MemorySlotInfo(BaseModel):
    locator: str
    installed: bool
    size_gb: Optional[float] = None
    memory_type: Optional[str] = None
    speed: Optional[str] = None
    manufacturer: Optional[str] = None


class MemoryUpgradeInfo(BaseModel):
    maximum_capacity_gb: Optional[float] = None
    total_slots: Optional[int] = None
    used_slots: Optional[int] = None
    free_slots: Optional[int] = None
    installed_total_gb: Optional[float] = None
    upgradable_headroom_gb: Optional[float] = None
    max_per_slot_gb: Optional[float] = None
    slots: list[MemorySlotInfo] = Field(default_factory=list)


class StorageDevice(BaseModel):
    name: str
    size: str
    media_kind: str
    transport: Optional[str] = None
    rotational: Optional[bool] = None
    model: Optional[str] = None
    mountpoints: list[str] = Field(default_factory=list)


class GpuDevice(BaseModel):
    slot: Optional[str] = None
    vendor: str
    device_name: str
    gpu_class: str
    vram: Optional[str] = None


class BatteryInfo(BaseModel):
    status: Optional[str] = None
    charge_percent: Optional[int] = None
    cycle_count: Optional[int] = None
    health_percent: Optional[float] = None


class SystemBoardInfo(BaseModel):
    vendor: Optional[str] = None
    product_name: Optional[str] = None
    product_version: Optional[str] = None
    bios_version: Optional[str] = None


def _parse_int(val: str | None) -> int | None:
    if not val:
        return None
    m = re.search(r"\d+", val)
    return int(m.group(0)) if m else None


def _parse_float(val: str | None) -> float | None:
    if not val:
        return None
    m = re.search(r"\d+(?:\.\d+)?", val)
    return float(m.group(0)) if m else None


def _size_str_to_gb(size_str: str) -> float | None:
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(TB|TiB|GB|GiB|MB|MiB)\s*$", size_str, re.I)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("tb", "tib"):
        return round(num * 1024.0, 2)
    if unit in ("gb", "gib"):
        return round(num, 2)
    if unit in ("mb", "mib"):
        return round(num / 1024.0, 2)
    return None


def parse_cpu_info(stdout: str) -> CpuInfo:
    """Parse both `lscpu` text output and `lscpu -J` JSON output."""
    kv: dict[str, str] = {}
    stripped = stdout.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        for item in data.get("lscpu", []):
            field = str(item.get("field", "")).rstrip(":").strip().lower()
            kv[field] = str(item.get("data", "")).strip()
    else:
        for line in stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip().lower()] = v.strip()

    cores_per_socket = _parse_int(kv.get("core(s) per socket"))
    sockets = _parse_int(kv.get("socket(s)"))
    physical = (cores_per_socket * sockets) if (cores_per_socket and sockets) else cores_per_socket

    return CpuInfo(
        architecture=kv.get("architecture"),
        vendor_id=kv.get("vendor id"),
        model_name=kv.get("model name"),
        logical_cpus=_parse_int(kv.get("cpu(s)")),
        physical_cores=physical,
        sockets=sockets,
        threads_per_core=_parse_int(kv.get("thread(s) per core")),
        max_mhz=_parse_float(kv.get("cpu max mhz")),
        l3_cache=kv.get("l3 cache"),
        virtualization=kv.get("virtualization"),
    )


def parse_memory_summary(free_stdout: str | None = None, proc_meminfo: str | None = None) -> MemorySummary:
    """Parse `free -b` or fall back to `/proc/meminfo`."""
    if free_stdout:
        mem_line = next((ln for ln in free_stdout.splitlines() if ln.lower().startswith("mem:")), None)
        swap_line = next((ln for ln in free_stdout.splitlines() if ln.lower().startswith("swap:")), None)
        if mem_line:
            parts = mem_line.split()
            total_b = int(parts[1])
            used_b = int(parts[2])
            avail_b = int(parts[6]) if len(parts) >= 7 else int(parts[3])
            swap_total_b = int(swap_line.split()[1]) if swap_line and len(swap_line.split()) >= 2 else 0
            gib = 1024**3
            return MemorySummary(
                total_gb=round(total_b / gib, 2),
                used_gb=round(used_b / gib, 2),
                available_gb=round(avail_b / gib, 2),
                swap_total_gb=round(swap_total_b / gib, 2),
                source="free -b",
            )

    if proc_meminfo:
        kv: dict[str, int] = {}
        for line in proc_meminfo.splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
            if m:
                kv[m.group(1)] = int(m.group(2))
        total_kb = kv.get("MemTotal", 0)
        avail_kb = kv.get("MemAvailable", kv.get("MemFree", 0))
        used_kb = max(0, total_kb - avail_kb)
        swap_kb = kv.get("SwapTotal", 0)
        kib_to_gib = 1024.0 * 1024.0
        return MemorySummary(
            total_gb=round(total_kb / kib_to_gib, 2),
            used_gb=round(used_kb / kib_to_gib, 2),
            available_gb=round(avail_kb / kib_to_gib, 2),
            swap_total_gb=round(swap_kb / kib_to_gib, 2),
            source="/proc/meminfo",
        )

    raise ValueError("Neither free -b output nor /proc/meminfo provided")


def parse_dmi_memory(dmidecode_stdout: str) -> MemoryUpgradeInfo:
    """Parse `dmidecode -t memory` SMBIOS Type 16 and Type 17 blocks."""
    max_cap_match = re.search(r"Maximum Capacity:\s*(.+)", dmidecode_stdout)
    max_cap_gb = _size_str_to_gb(max_cap_match.group(1)) if max_cap_match else None

    num_dev_match = re.search(r"Number Of Devices:\s*(\d+)", dmidecode_stdout)
    declared_slots = int(num_dev_match.group(1)) if num_dev_match else None

    # Split on Memory Device sections
    blocks = re.split(r"\nHandle\s+0x[0-9a-fA-F]+,\s+DMI type 17[^\n]*\n", dmidecode_stdout)
    slots: list[MemorySlotInfo] = []
    for block in blocks[1:]:
        if "Memory Device" not in block:
            continue
        size_m = re.search(r"^\s*Size:\s*(.+)$", block, re.M)
        loc_m = re.search(r"^\s*Locator:\s*(.+)$", block, re.M)
        type_m = re.search(r"^\s*Type:\s*(.+)$", block, re.M)
        speed_m = re.search(r"^\s*(?:Configured Memory )?Speed:\s*(.+)$", block, re.M)
        mfg_m = re.search(r"^\s*Manufacturer:\s*(.+)$", block, re.M)

        raw_size = size_m.group(1).strip() if size_m else "Unknown"
        installed = "no module installed" not in raw_size.lower() and "unknown" not in raw_size.lower()
        size_gb = _size_str_to_gb(raw_size) if installed else None

        slots.append(
            MemorySlotInfo(
                locator=loc_m.group(1).strip() if loc_m else f"Slot {len(slots)}",
                installed=installed,
                size_gb=size_gb,
                memory_type=type_m.group(1).strip() if (installed and type_m) else None,
                speed=speed_m.group(1).strip() if (installed and speed_m) else None,
                manufacturer=mfg_m.group(1).strip() if (installed and mfg_m) else None,
            )
        )

    total_slots = len(slots) if slots else declared_slots
    used_slots = sum(1 for s in slots if s.installed)
    free_slots = (total_slots - used_slots) if total_slots is not None else None
    installed_total = round(sum(s.size_gb or 0.0 for s in slots if s.installed), 2)

    headroom = None
    max_per_slot = None
    if max_cap_gb is not None:
        headroom = max(0.0, round(max_cap_gb - installed_total, 2))
        if total_slots and total_slots > 0:
            max_per_slot = round(max_cap_gb / total_slots, 2)

    return MemoryUpgradeInfo(
        maximum_capacity_gb=max_cap_gb,
        total_slots=total_slots,
        used_slots=used_slots,
        free_slots=free_slots,
        installed_total_gb=installed_total,
        upgradable_headroom_gb=headroom,
        max_per_slot_gb=max_per_slot,
        slots=slots,
    )


def _collect_mountpoints(node: dict[str, Any]) -> list[str]:
    mounts: list[str] = []
    if node.get("mountpoint"):
        mounts.append(str(node["mountpoint"]))
    for child in node.get("children", []) or []:
        mounts.extend(_collect_mountpoints(child))
    return mounts


def parse_block_devices(lsblk_json: str) -> list[StorageDevice]:
    """Parse `lsblk -J` output and classify NVMe SSD vs SATA SSD vs HDD."""
    payload = json.loads(lsblk_json)
    devices: list[StorageDevice] = []
    for dev in payload.get("blockdevices", []):
        if dev.get("type") not in ("disk", None):
            continue
        name = str(dev.get("name", ""))
        tran = str(dev.get("tran")).lower() if dev.get("tran") else None
        raw_rota = dev.get("rota")
        rota = raw_rota if isinstance(raw_rota, bool) else (str(raw_rota) in ("1", "true", "True") if raw_rota is not None else None)

        if tran == "nvme" or name.startswith("nvme"):
            media_kind = "NVMe SSD"
        elif rota is False:
            media_kind = "SSD (non-NVMe)"
        elif rota is True:
            media_kind = "HDD (rotational)"
        else:
            media_kind = "Unknown"

        devices.append(
            StorageDevice(
                name=name,
                size=str(dev.get("size", "")),
                media_kind=media_kind,
                transport=tran,
                rotational=rota,
                model=str(dev["model"]).strip() if dev.get("model") else None,
                mountpoints=_collect_mountpoints(dev),
            )
        )
    return devices


def parse_gpu_info(lspci_stdout: str, nvidia_smi_stdout: str | None = None) -> list[GpuDevice]:
    """Parse `lspci -vmm` (or standard `lspci`) for VGA / 3D / Display controllers."""
    gpus: list[GpuDevice] = []

    if "Class:" in lspci_stdout:
        blocks = [b.strip() for b in lspci_stdout.strip().split("\n\n") if b.strip()]
        for block in blocks:
            kv: dict[str, str] = {}
            for line in block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    kv[k.strip().lower()] = v.strip()
            cls = kv.get("class", "")
            if any(tag in cls.lower() for tag in ("vga", "3d", "display")):
                gpus.append(
                    GpuDevice(
                        slot=kv.get("slot"),
                        vendor=kv.get("vendor", "Unknown"),
                        device_name=kv.get("device", "Unknown"),
                        gpu_class=cls,
                    )
                )
    else:
        for line in lspci_stdout.splitlines():
            m = re.match(r"^(\S+)\s+(VGA compatible controller|3D controller|Display controller):\s*(.+)$", line, re.I)
            if m:
                gpus.append(
                    GpuDevice(
                        slot=m.group(1),
                        vendor="",
                        device_name=m.group(3).strip(),
                        gpu_class=m.group(2),
                    )
                )

    if nvidia_smi_stdout and gpus:
        first_line = nvidia_smi_stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 2:
            for gpu in gpus:
                if "nvidia" in gpu.vendor.lower() or "nvidia" in gpu.device_name.lower():
                    gpu.vram = parts[1]
    return gpus


def parse_battery_info(sysfs_files: dict[str, str | None]) -> BatteryInfo:
    """Parse /sys/class/power_supply/BAT0/* files."""
    status = (sysfs_files.get("/sys/class/power_supply/BAT0/status") or "").strip() or None
    cap = _parse_int(sysfs_files.get("/sys/class/power_supply/BAT0/capacity"))
    cycles = _parse_int(sysfs_files.get("/sys/class/power_supply/BAT0/cycle_count"))
    full = _parse_float(sysfs_files.get("/sys/class/power_supply/BAT0/energy_full"))
    design = _parse_float(sysfs_files.get("/sys/class/power_supply/BAT0/energy_full_design"))
    health = round((full / design) * 100.0, 1) if (full and design and design > 0) else None
    return BatteryInfo(status=status, charge_percent=cap, cycle_count=cycles, health_percent=health)


def parse_system_board(sysfs_files: dict[str, str | None], dmidecode_stdout: str | None = None) -> SystemBoardInfo:
    """Parse unprivileged /sys/class/dmi/id/* with dmidecode fallback."""
    vendor = (sysfs_files.get("/sys/class/dmi/id/sys_vendor") or "").strip() or None
    product = (sysfs_files.get("/sys/class/dmi/id/product_name") or "").strip() or None
    version = (sysfs_files.get("/sys/class/dmi/id/product_version") or "").strip() or None
    bios = (sysfs_files.get("/sys/class/dmi/id/bios_version") or "").strip() or None

    if dmidecode_stdout and not (vendor and version):
        m_mfg = re.search(r"Manufacturer:\s*(.+)", dmidecode_stdout)
        m_prod = re.search(r"Product Name:\s*(.+)", dmidecode_stdout)
        m_ver = re.search(r"Version:\s*(.+)", dmidecode_stdout)
        vendor = vendor or (m_mfg.group(1).strip() if m_mfg else None)
        product = product or (m_prod.group(1).strip() if m_prod else None)
        version = version or (m_ver.group(1).strip() if m_ver else None)

    return SystemBoardInfo(
        vendor=vendor,
        product_name=product,
        product_version=version,
        bios_version=bios,
    )
