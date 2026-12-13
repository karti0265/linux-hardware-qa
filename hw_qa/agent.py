"""Multi-turn Hardware Q&A orchestrator with Ollama, Gemini, OpenAI, and Offline modes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from hw_qa.config import Settings
from hw_qa.safety import SecurityViolationError
from hw_qa.tools import ToolExecutionOutput, ToolRegistry


SYSTEM_PROMPT = """You are a local Linux Hardware Q&A Assistant.
CRITICAL RULES:
1. NEVER guess or hallucinate hardware specifications. Always call the appropriate inspection tools before answering.
2. Base your answer STRICTLY on the JSON returned by the tools (and any cached tool JSON from earlier turns).
3. If a tool returns status="PARTIAL" or status="PERMISSION_DENIED" or lacks the requested field, explicitly state what you DO know and say "I don't know / cannot verify <missing detail>" along with why (e.g., dmidecode requires root privileges or tool unavailable).
4. For follow-up questions (e.g., "and what about the GPU?"), reuse already-gathered facts if sufficient, or call only the newly needed tool(s).
5. Answer clearly and concisely in plain language with exact numbers and units."""


@dataclass
class AgentTurnResult:
    answer: str
    provider_used: str
    tools_executed: list[ToolExecutionOutput] = field(default_factory=list)
    used_cache_for: list[str] = field(default_factory=list)


class HardwareQAAgent:
    """Conversational hardware assistant keeping session memory & cached hardware facts."""

    def __init__(
        self,
        registry: ToolRegistry,
        settings: Settings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.registry = registry
        self.settings = settings
        self._http_client = http_client
        self.history: list[dict[str, str]] = []
        self.cached_facts: dict[str, ToolExecutionOutput] = {}
        self.last_topic: str | None = None
        self.active_provider = self._resolve_provider()

    def reset_session(self) -> None:
        self.history.clear()
        self.cached_facts.clear()
        self.last_topic = None

    def invalidate_cache(self) -> None:
        self.cached_facts.clear()

    def _ollama_reachable(self) -> bool:
        try:
            url = f"{self.settings.ollama_base_url.rstrip('/')}/api/tags"
            if self._http_client is not None:
                resp = self._http_client.get(url, timeout=0.5)
            else:
                resp = httpx.get(url, timeout=0.5)
            return resp.status_code == 200
        except Exception:
            return False

    def _resolve_provider(self) -> str:
        pref = self.settings.llm_provider
        if self.settings.privacy_strict_local:
            if pref in ("gemini", "openai"):
                raise SecurityViolationError(
                    f"Cloud LLM '{pref}' blocked because privacy_strict_local=True"
                )
            if pref == "ollama":
                return "ollama"
            if pref == "offline":
                return "offline"
            return "ollama" if self._ollama_reachable() else "offline"

        if pref != "auto":
            return pref
        if self._ollama_reachable():
            return "ollama"
        if self.settings.gemini_api_key:
            return "gemini"
        if self.settings.openai_api_key:
            return "openai"
        return "offline"

    def ask(self, question: str) -> AgentTurnResult:
        """Process one user question with multi-turn context and safe tool execution."""
        provider = self.active_provider
        if provider == "ollama":
            try:
                return self._run_ollama(question)
            except Exception:
                pass
        elif provider == "gemini":
            try:
                return self._run_gemini(question)
            except Exception:
                pass
        elif provider == "openai":
            try:
                return self._run_openai(question)
            except Exception:
                pass
        return self._run_offline(question)

    def _execute_or_cache(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        executed: list[ToolExecutionOutput],
        used_cache: list[str],
    ) -> ToolExecutionOutput:
        # Cache parameterless tool calls within a session unless previous run had an error
        if not args and tool_name in self.cached_facts and self.cached_facts[tool_name].status == "OK":
            used_cache.append(tool_name)
            return self.cached_facts[tool_name]
        out = self.registry.execute_tool(tool_name, args)
        executed.append(out)
        if not args:
            self.cached_facts[tool_name] = out
        return out

    # --- 1. Local Ollama Tool-Calling Loop ---

    def _run_ollama(self, question: str) -> AgentTurnResult:
        executed: list[ToolExecutionOutput] = []
        used_cache: list[str] = []
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history,
            {"role": "user", "content": question},
        ]
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        tools = self.registry.to_openai_tools()

        for _ in range(4):
            payload = {"model": self.settings.ollama_model, "messages": msgs, "tools": tools, "stream": False}
            if self._http_client is not None:
                resp = self._http_client.post(url, json=payload, timeout=30.0)
            else:
                resp = httpx.post(url, json=payload, timeout=30.0)
            resp.raise_for_status()
            msg = resp.json()["message"]
            msgs.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = str(msg.get("content", "")).strip()
                self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
                return AgentTurnResult(answer=answer, provider_used=f"ollama:{self.settings.ollama_model}", tools_executed=executed, used_cache_for=used_cache)

            for tc in tool_calls:
                fn = tc["function"]
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                out = self._execute_or_cache(fn["name"], args, executed, used_cache)
                msgs.append({"role": "tool", "content": out.model_dump_json()})

        raise RuntimeError("Exceeded max tool-calling rounds in Ollama loop")

    # --- 2. Gemini Tool-Calling Loop ---

    def _run_gemini(self, question: str) -> AgentTurnResult:
        executed: list[ToolExecutionOutput] = []
        used_cache: list[str] = []
        contents: list[dict[str, Any]] = [
            {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
            for m in self.history
        ]
        contents.append({"role": "user", "parts": [{"text": question}]})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.settings.gemini_model}:generateContent"
        headers = {"x-goog-api-key": str(self.settings.gemini_api_key), "Content-Type": "application/json"}
        decls = self.registry.to_gemini_declarations()

        for _ in range(4):
            body = {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "tools": [{"functionDeclarations": decls}],
                "generationConfig": {"temperature": 0.1},
            }
            if self._http_client is not None:
                resp = self._http_client.post(url, headers=headers, json=body, timeout=25.0)
            else:
                resp = httpx.post(url, headers=headers, json=body, timeout=25.0)
            resp.raise_for_status()
            candidate_content = resp.json()["candidates"][0]["content"]
            contents.append(candidate_content)
            parts = candidate_content.get("parts", [])

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text_parts = [p["text"] for p in parts if "text" in p]
                answer = "\n".join(text_parts).strip()
                self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
                return AgentTurnResult(answer=answer, provider_used=f"gemini:{self.settings.gemini_model}", tools_executed=executed, used_cache_for=used_cache)

            response_parts = []
            for fc in fn_calls:
                out = self._execute_or_cache(fc["name"], fc.get("args") or {}, executed, used_cache)
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": fc["name"],
                            "response": json.loads(out.model_dump_json()),
                        }
                    }
                )
            contents.append({"role": "user", "parts": response_parts})

        raise RuntimeError("Exceeded max tool-calling rounds in Gemini loop")

    # --- 3. OpenAI Tool-Calling Loop ---

    def _run_openai(self, question: str) -> AgentTurnResult:
        executed: list[ToolExecutionOutput] = []
        used_cache: list[str] = []
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history,
            {"role": "user", "content": question},
        ]
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        tools = self.registry.to_openai_tools()

        for _ in range(4):
            body = {"model": self.settings.openai_model, "messages": msgs, "tools": tools, "temperature": 0.1}
            if self._http_client is not None:
                resp = self._http_client.post(url, headers=headers, json=body, timeout=25.0)
            else:
                resp = httpx.post(url, headers=headers, json=body, timeout=25.0)
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            msgs.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = str(msg.get("content", "")).strip()
                self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
                return AgentTurnResult(answer=answer, provider_used=f"openai:{self.settings.openai_model}", tools_executed=executed, used_cache_for=used_cache)

            for tc in tool_calls:
                fn = tc["function"]
                args = json.loads(fn["arguments"]) if fn.get("arguments") else {}
                out = self._execute_or_cache(fn["name"], args, executed, used_cache)
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out.model_dump_json()})

        raise RuntimeError("Exceeded max tool-calling rounds in OpenAI loop")

    # --- 4. Offline Deterministic Tool-Calling & Grounded Synthesizer ---

    def _plan_tools_offline(self, question: str) -> tuple[list[str], str]:
        q = question.lower()
        available = set(self.registry.list_tool_names())
        planned: list[str] = []
        topic = self.last_topic or "unknown"

        if any(k in q for k in ("ram", "memory", "dimm", "slot", "upgrade", "ddr")):
            topic = "memory"
            if any(k in q for k in ("add", "more", "upgrade", "slot", "max", "capacity", "speed", "ddr", "stick")):
                if "get_memory_upgrade_info" in available:
                    planned.append("get_memory_upgrade_info")
                if "get_memory_summary" in available:
                    planned.append("get_memory_summary")
            else:
                if "get_memory_summary" in available:
                    planned.append("get_memory_summary")
        if any(k in q for k in ("ssd", "nvme", "hdd", "disk", "drive", "storage", "partition", "mount")):
            topic = "storage"
            if "get_storage_devices" in available:
                planned.append("get_storage_devices")
        if any(k in q for k in ("gpu", "graphics", "vga", "nvidia", "amd", "iris", "display", "vram")):
            topic = "gpu"
            if "get_gpu_info" in available:
                planned.append("get_gpu_info")
        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread", "threads", "clock", "ghz", "mhz", "intel", "ryzen", "cache")):
            topic = "cpu"
            if "get_cpu_info" in available:
                planned.append("get_cpu_info")
        if any(k in q for k in ("battery", "charge", "cycle", "wear")):
            topic = "battery"
            if "get_battery_health" in available:
                planned.append("get_battery_health")
        if any(k in q for k in ("laptop", "model", "bios", "vendor", "lenovo", "thinkpad", "board", "system")):
            topic = "system"
            if "get_system_info" in available:
                planned.append("get_system_info")

        # Handle conversational follow-ups referencing the previous topic ("how fast is it?", "what about slots?")
        if not planned and self.last_topic == "memory" and re.search(r"\b(it|that|slots?|speed|fast|much)\b", q):
            topic = "memory"
            if "get_memory_upgrade_info" in available:
                planned.append("get_memory_upgrade_info")
        elif not planned and self.last_topic == "storage" and re.search(r"\b(it|that|model|big|size)\b", q):
            topic = "storage"
            if "get_storage_devices" in available:
                planned.append("get_storage_devices")
        elif not planned and self.last_topic == "cpu" and re.search(r"\b(it|that|fast|cores?|threads?)\b", q):
            topic = "cpu"
            if "get_cpu_info" in available:
                planned.append("get_cpu_info")

        return planned, topic

    def _run_offline(self, question: str) -> AgentTurnResult:
        planned, topic = self._plan_tools_offline(question)
        executed: list[ToolExecutionOutput] = []
        used_cache: list[str] = []
        results: dict[str, ToolExecutionOutput] = {}

        for tool_name in planned:
            results[tool_name] = self._execute_or_cache(tool_name, None, executed, used_cache)

        self.last_topic = topic
        answer = self._synthesize_offline_answer(question, results)
        self.history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        return AgentTurnResult(
            answer=answer,
            provider_used="offline-deterministic",
            tools_executed=executed,
            used_cache_for=used_cache,
        )

    def _synthesize_offline_answer(self, question: str, results: dict[str, ToolExecutionOutput]) -> str:
        if not results:
            return (
                "I don't know — I cannot verify that hardware detail from the allow-listed "
                "inspection tools available on this machine."
            )

        q = question.lower()
        parts: list[str] = []

        if "get_memory_upgrade_info" in results:
            out = results["get_memory_upgrade_info"]
            d = out.data
            if out.status == "OK" and d.get("total_slots") is not None:
                installed = int(d["installed_total_gb"]) if float(d["installed_total_gb"]).is_integer() else d["installed_total_gb"]
                max_cap = int(d["maximum_capacity_gb"]) if d.get("maximum_capacity_gb") and float(d["maximum_capacity_gb"]).is_integer() else d.get("maximum_capacity_gb")
                max_stick = int(d["max_per_slot_gb"]) if d.get("max_per_slot_gb") and float(d["max_per_slot_gb"]).is_integer() else d.get("max_per_slot_gb")
                installed_slots = [s for s in d.get("slots", []) if s.get("installed")]
                spec_str = ""
                if installed_slots and installed_slots[0].get("memory_type"):
                    spec_str = f" ({installed_slots[0]['memory_type']} @ {installed_slots[0].get('speed', 'unknown speed')})"
                msg = f"You have {installed} GB installed in {d['used_slots']} of {d['total_slots']} slots{spec_str}."
                if max_cap is not None:
                    msg += f" The board supports up to {max_cap} GB"
                    if d.get("free_slots", 0) > 0 and max_stick is not None:
                        msg += f", so you can add a stick of up to {max_stick} GB in the {d['free_slots']} free slot."
                    elif d.get("free_slots", 0) == 0:
                        msg += ", and all slots are currently occupied."
                    else:
                        msg += "."
                parts.append(msg)
            else:
                installed = d.get("installed_total_gb")
                lim = "; ".join(out.limitations) if out.limitations else "DMI memory table unavailable."
                parts.append(
                    f"You have {installed} GB of RAM installed, but I cannot determine how many slots are free "
                    f"or the maximum capacity the board supports. ({lim})"
                )
        elif "get_memory_summary" in results:
            d = results["get_memory_summary"].data
            parts.append(
                f"You have {d['total_gb']} GiB of RAM total ({d['used_gb']} GiB used, "
                f"{d['available_gb']} GiB available; swap {d['swap_total_gb']} GiB) [source: {d['source']}]."
            )

        if "get_storage_devices" in results:
            devs = results["get_storage_devices"].data.get("devices", [])
            if not devs:
                parts.append("No block storage devices were returned by lsblk.")
            else:
                lines = []
                for dev in devs:
                    mounts = f", mounted at {', '.join(dev['mountpoints'])}" if dev.get("mountpoints") else ""
                    model = f" ({dev['model']})" if dev.get("model") else ""
                    lines.append(f"`/dev/{dev['name']}`: {dev['size']} **{dev['media_kind']}**{model}{mounts}")
                if "nvme" in q:
                    has_nvme = any("nvme" in d["media_kind"].lower() for d in devs)
                    prefix = "Yes, your drive is NVMe: " if has_nvme else "No, no NVMe drive was detected: "
                    parts.append(prefix + "; ".join(lines) + ".")
                else:
                    parts.append("Storage devices: " + "; ".join(lines) + ".")

        if "get_gpu_info" in results:
            gpus = results["get_gpu_info"].data.get("gpus", [])
            if not gpus:
                parts.append("I could not detect any GPU controller via lspci.")
            else:
                gpu_strs = []
                for g in gpus:
                    vram = f", VRAM: {g['vram']}" if g.get("vram") else ""
                    gpu_strs.append(f"{g['vendor']} {g['device_name']} ({g['gpu_class']}, PCI {g['slot']}{vram})".strip())
                parts.append("Detected GPU: " + "; ".join(gpu_strs) + ".")

        if "get_cpu_info" in results:
            d = results["get_cpu_info"].data
            mhz = f", up to {d['max_mhz']:.0f} MHz" if d.get("max_mhz") else ""
            cache = f", L3 cache {d['l3_cache']}" if d.get("l3_cache") else ""
            parts.append(
                f"CPU: {d.get('model_name')} ({d.get('architecture')}, "
                f"{d.get('physical_cores')} physical cores / {d.get('logical_cpus')} logical CPUs{mhz}{cache})."
            )

        if "get_battery_health" in results:
            d = results["get_battery_health"].data
            health = f", wear health {d['health_percent']}%" if d.get("health_percent") is not None else ""
            cycles = f", {d['cycle_count']} charge cycles" if d.get("cycle_count") is not None else ""
            parts.append(f"Battery: {d.get('charge_percent')}% ({d.get('status')}{cycles}{health}).")

        if "get_system_info" in results:
            d = results["get_system_info"].data
            parts.append(
                f"System: {d.get('vendor')} {d.get('product_version') or d.get('product_name')} "
                f"(BIOS {d.get('bios_version') or 'unknown'})."
            )

        return "\n".join(parts)
