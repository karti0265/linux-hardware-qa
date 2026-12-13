"""Test suite for the Local Linux Hardware Q&A Assistant."""

from __future__ import annotations

import json
import platform

import httpx
import pytest
from fastapi.testclient import TestClient

from hw_qa.agent import HardwareQAAgent
from hw_qa.config import Settings
from hw_qa.web import create_web_app
from hw_qa.fixtures import SIMULATED_COMMAND_OUTPUTS, SIMULATED_PROC_SYS_FILES
from hw_qa.parsers import (
    parse_battery_info,
    parse_block_devices,
    parse_cpu_info,
    parse_dmi_memory,
    parse_gpu_info,
    parse_memory_summary,
)
from hw_qa.safety import (
    CapabilityDiscovery,
    SafeSystemExecutor,
    SecurityViolationError,
    validate_scalar_param,
)
from hw_qa.tools import ToolRegistry


def _make_agent(
    *,
    permission_denied: bool = False,
    privacy_strict_local: bool = True,
    llm_provider: str = "offline",
    gemini_api_key: str | None = None,
    http_client: httpx.Client | None = None,
) -> tuple[HardwareQAAgent, SafeSystemExecutor, ToolRegistry]:
    cfg = Settings(
        backend_mode="simulated",
        privacy_strict_local=privacy_strict_local,
        llm_provider=llm_provider,
        gemini_api_key=gemini_api_key,
        openai_api_key=None,
        simulate_dmidecode_permission_denied=permission_denied,
    )
    caps = CapabilityDiscovery(cfg)
    executor = SafeSystemExecutor(cfg, caps)
    registry = ToolRegistry(executor)
    agent = HardwareQAAgent(registry, cfg, http_client=http_client)
    return agent, executor, registry


def test_security_allow_list_and_injection_blocking() -> None:
    _, executor, registry = _make_agent()

    for bad in ("bash", "rm -rf /", "dmidecode; id", "lscpu && whoami", "../etc/passwd"):
        with pytest.raises(SecurityViolationError):
            executor.run_command(bad)

    with pytest.raises(SecurityViolationError):
        registry.execute_tool("run_arbitrary_shell", {"cmd": "ls"})

    for bad_path in ("/etc/shadow", "/etc/passwd", "/proc/../etc/passwd", "/home/user/.ssh/id_rsa"):
        with pytest.raises(SecurityViolationError):
            executor.read_proc_sys(bad_path)

    for bad_filter in ("nvme0n1; id", "sda | cat", "../../dev/sda", "$(whoami)"):
        with pytest.raises(SecurityViolationError):
            validate_scalar_param(bad_filter, "device_filter")

    assert validate_scalar_param("nvme0n1", "device_filter") == "nvme0n1"


def test_parsers_handle_text_and_json_formats() -> None:
    # lscpu text
    cpu_text = parse_cpu_info(SIMULATED_COMMAND_OUTPUTS["lscpu"])
    assert cpu_text.model_name == "13th Gen Intel(R) Core(TM) i7-1365U"
    assert cpu_text.physical_cores == 10
    assert cpu_text.logical_cpus == 16

    # lscpu -J JSON across newer util-linux distros
    lscpu_json = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "Model name:", "data": "AMD Ryzen 7 7840U"},
                {"field": "CPU(s):", "data": "16"},
                {"field": "Core(s) per socket:", "data": "8"},
                {"field": "Socket(s):", "data": "1"},
            ]
        }
    )
    cpu_json = parse_cpu_info(lscpu_json)
    assert cpu_json.model_name == "AMD Ryzen 7 7840U"
    assert cpu_json.physical_cores == 8

    # dmidecode memory
    dmi = parse_dmi_memory(SIMULATED_COMMAND_OUTPUTS["dmidecode_memory"])
    assert dmi.maximum_capacity_gb == 64.0
    assert dmi.total_slots == 2
    assert dmi.used_slots == 1
    assert dmi.free_slots == 1
    assert dmi.installed_total_gb == 16.0
    assert dmi.max_per_slot_gb == 32.0
    assert dmi.slots[0].memory_type == "DDR5"

    # lsblk -J
    disks = parse_block_devices(SIMULATED_COMMAND_OUTPUTS["lsblk"])
    assert len(disks) == 1
    assert disks[0].media_kind == "NVMe SSD"
    assert "/" in disks[0].mountpoints

    # free -b and /proc/meminfo fallback
    mem_free = parse_memory_summary(free_stdout=SIMULATED_COMMAND_OUTPUTS["free"])
    mem_proc = parse_memory_summary(proc_meminfo=SIMULATED_PROC_SYS_FILES["/proc/meminfo"])
    assert 15.0 < mem_free.total_gb < 17.0
    assert 15.0 < mem_proc.total_gb < 17.0

    # lspci -vmm + nvidia-smi enrichment
    gpus = parse_gpu_info(SIMULATED_COMMAND_OUTPUTS["lspci"])
    assert len(gpus) == 1
    assert "Iris Xe" in gpus[0].device_name

    # battery sysfs
    bat = parse_battery_info(SIMULATED_PROC_SYS_FILES)
    assert bat.charge_percent == 82
    assert bat.cycle_count == 47
    assert bat.health_percent is not None and 90.0 < bat.health_percent < 95.0


def test_capability_discovery_hides_missing_tools() -> None:
    cfg = Settings(backend_mode="simulated", privacy_strict_local=True, llm_provider="offline")
    caps = CapabilityDiscovery(cfg)
    # Simulate a minimal distro lacking dmidecode and lspci
    caps.available_commands.pop("dmidecode_memory", None)
    caps.available_commands.pop("lspci", None)
    caps.available_commands.pop("nvidia_smi", None)

    executor = SafeSystemExecutor(cfg, caps)
    registry = ToolRegistry(executor)
    names = registry.list_tool_names()
    assert "get_gpu_info" not in names
    assert "get_cpu_info" in names


def test_ram_upgrade_followups_cache_and_anti_hallucination() -> None:
    agent, _, _ = _make_agent(permission_denied=False)

    # Turn 1: RAM upgrade
    r1 = agent.ask("Can I add more RAM, and how much?")
    assert "16 GB" in r1.answer
    assert "1 of 2 slots" in r1.answer
    assert "64 GB" in r1.answer
    assert "32 GB" in r1.answer

    # Turn 2: Follow-up on RAM speed reuses cached facts without re-running dmidecode
    r2 = agent.ask("What speed is it running at?")
    assert "5200 MT/s" in r2.answer
    assert "get_memory_upgrade_info" in r2.used_cache_for
    assert r2.tools_executed == []

    # Turn 3: NVMe check
    r3 = agent.ask("Is my SSD NVMe?")
    assert "Yes" in r3.answer and "NVMe SSD" in r3.answer

    # Turn 4: Follow-up GPU
    r4 = agent.ask("And what about the GPU?")
    assert "Iris Xe Graphics" in r4.answer

    # Turn 5: Unsupported hardware detail -> explicit "I don't know"
    r5 = agent.ask("What is the serial number of my Thunderbolt dock?")
    assert "I don't know" in r5.answer


def test_non_root_dmidecode_fallback_refuses_to_hallucinate_slots() -> None:
    agent, _, _ = _make_agent(permission_denied=True)
    res = agent.ask("Can I add more RAM, and how much?")

    assert res.tools_executed[0].status == "PARTIAL"
    assert "cannot determine" in res.answer.lower()
    assert "dmidecode" in res.answer.lower()
    # Must NOT hallucinate 64 GB or 2 slots when dmidecode is denied
    assert "64 GB" not in res.answer
    assert "1 of 2 slots" not in res.answer


def test_privacy_strict_local_blocks_cloud_providers() -> None:
    with pytest.raises(SecurityViolationError):
        _make_agent(privacy_strict_local=True, llm_provider="gemini", gemini_api_key="fake")


def test_ollama_and_gemini_tool_calling_loops() -> None:
    # 1. Mock Ollama native tool-calling loop
    ollama_calls = {"n": 0}

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})
        ollama_calls["n"] += 1
        if ollama_calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "get_gpu_info", "arguments": {}}}],
                    }
                },
            )
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Your laptop has Intel Iris Xe Graphics."}},
        )

    with httpx.Client(transport=httpx.MockTransport(ollama_handler)) as o_client:
        agent, _, _ = _make_agent(privacy_strict_local=True, llm_provider="ollama", http_client=o_client)
        res = agent.ask("What GPU do I have?")
        assert res.provider_used.startswith("ollama:")
        assert res.tools_executed[0].tool_name == "get_gpu_info"
        assert "Iris Xe" in res.answer

    # 2. Mock Gemini functionCall -> functionResponse loop
    gem_calls = {"n": 0}

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        gem_calls["n"] += 1
        if gem_calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"functionCall": {"name": "get_storage_devices", "args": {}}}],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Yes, `/dev/nvme0n1` is a 953.9G NVMe SSD."}],
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as g_client:
        agent, _, _ = _make_agent(
            privacy_strict_local=False,
            llm_provider="gemini",
            gemini_api_key="gem_test",
            http_client=g_client,
        )
        res = agent.ask("Is my SSD NVMe?")
        assert res.provider_used.startswith("gemini:")
        assert res.tools_executed[0].tool_name == "get_storage_devices"
        assert "NVMe" in res.answer


def test_web_ui_and_chat_endpoints() -> None:
    cfg = Settings(
        backend_mode="simulated",
        privacy_strict_local=True,
        llm_provider="offline",
        gemini_api_key=None,
        openai_api_key=None,
    )
    app = create_web_app(cfg)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert "Local Linux Hardware Q&A Assistant" in client.get("/").text

        tools_info = client.get("/api/tools").json()
        assert "get_memory_upgrade_info" in tools_info["tools"]
        assert tools_info["notice"]
        if platform.system() == "Darwin":
            assert tools_info["host_os"] == "macOS"
            assert "NOT a Linux machine" in tools_info["notice"]

        r1 = client.post("/api/chat", json={"message": "Can I add more RAM?", "session_id": "s1"}).json()
        assert "64 GB" in r1["answer"]
        if platform.system() == "Darwin":
            assert r1["host_os"] == "macOS"
            assert "NOT a Linux machine" in r1["notice"]

        # Toggle non-root simulation on same session -> refuses to hallucinate slots
        r2 = client.post(
            "/api/chat",
            json={"message": "Can I add more RAM?", "session_id": "s1", "simulate_no_root": True},
        ).json()
        assert "cannot determine" in r2["answer"].lower()

        probe = client.post("/api/security/probe", json={}).json()
        assert probe["command_blocked"].startswith("BLOCKED")
        assert probe["path_blocked"].startswith("BLOCKED")
