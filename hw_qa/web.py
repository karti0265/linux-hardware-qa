"""FastAPI web service and interactive chat UI for Render deployment."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hw_qa.agent import HardwareQAAgent
from hw_qa.config import Settings, settings as default_settings
from hw_qa.safety import CapabilityDiscovery, SafeSystemExecutor, SecurityViolationError
from hw_qa.tools import ToolRegistry


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    simulate_no_root: bool = False
    privacy_strict_local: bool = False


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    provider_used: str
    host_os: str
    backend_mode: str
    notice: str | None = None
    tools_executed: list[dict[str, Any]]
    used_cache_for: list[str]


class ResetRequest(BaseModel):
    session_id: str


class SecurityProbeRequest(BaseModel):
    command_id: str = "dmidecode; rm -rf /"
    proc_sys_path: str = "/etc/passwd"


CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Linux Hardware Q&A Assistant</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #131a26;
      --border: #233047;
      --text: #e6edf7;
      --muted: #93a4bd;
      --accent: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --red: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      min-height: 100vh;
      padding: 20px;
    }
    .app {
      width: 100%;
      max-width: 900px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .header {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .header h1 { margin: 0; font-size: 18px; color: var(--accent); }
    .meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 13px; }
    label.toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
      background: #1a2436;
      padding: 6px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }
    button.btn {
      background: #1a2436;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 13px;
      cursor: pointer;
    }
    button.btn:hover { border-color: var(--accent); }
    button.btn-primary {
      background: var(--accent);
      color: #06131f;
      border-color: var(--accent);
      font-weight: 600;
    }
    .notice-banner {
      display: none;
      background: #2b2111;
      border: 1px solid #92600a;
      color: #fde68a;
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 13px;
      line-height: 1.45;
    }
    .pills { display: flex; flex-wrap: wrap; gap: 8px; }
    .pill {
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 12px;
      cursor: pointer;
    }
    .pill:hover { border-color: var(--accent); color: var(--accent); }
    .chat-box {
      flex: 1;
      min-height: 420px;
      max-height: 60vh;
      overflow-y: auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .msg { display: flex; flex-direction: column; gap: 6px; max-width: 88%; }
    .msg.user { align-self: flex-end; align-items: flex-end; }
    .msg.bot { align-self: flex-start; align-items: flex-start; }
    .bubble {
      padding: 10px 14px;
      border-radius: 10px;
      font-size: 14px;
      line-height: 1.5;
      white-space: pre-wrap;
    }
    .msg.user .bubble { background: #1e3a5f; color: #f0f6ff; }
    .msg.bot .bubble { background: #0f1623; border: 1px solid var(--border); }
    .trace {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      color: var(--muted);
      background: #0a0e16;
      border: 1px solid #1d283b;
      border-radius: 8px;
      padding: 8px 10px;
      width: 100%;
    }
    .trace summary { cursor: pointer; color: var(--green); }
    .trace pre { margin: 8px 0 0; overflow-x: auto; color: #cbd5e1; }
    .composer { display: flex; gap: 10px; }
    .composer input {
      flex: 1;
      background: var(--panel);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 14px;
      outline: none;
    }
    .composer input:focus { border-color: var(--accent); }
  </style>
</head>
<body>
  <div class="app">
    <div class="header">
      <div>
        <h1>Local Linux Hardware Q&A Assistant</h1>
        <div class="meta" id="statusLine">Loading backend capabilities...</div>
      </div>
      <div class="controls">
        <label class="toggle" title="Deny root sudo dmidecode to test anti-hallucination fallback">
          <input type="checkbox" id="noRootToggle" />
          <span>Simulate Non-Root (no dmidecode)</span>
        </label>
        <label class="toggle" title="Block cloud LLMs and force local/offline mode">
          <input type="checkbox" id="strictLocalToggle" />
          <span>Strict Local Privacy</span>
        </label>
        <button class="btn" onclick="runSecurityProbe()">Test Injection Block</button>
        <button class="btn" onclick="resetChat()">Reset</button>
      </div>
    </div>

    <div class="notice-banner" id="noticeBanner"></div>

    <div class="pills">
      <button class="pill" onclick="sendPreset('Can I add more RAM, and how much?')">Can I add more RAM?</button>
      <button class="pill" onclick="sendPreset('What speed is it running at?')">Follow-up: What speed?</button>
      <button class="pill" onclick="sendPreset('Is my SSD NVMe?')">Is my SSD NVMe?</button>
      <button class="pill" onclick="sendPreset('And what about the GPU?')">And what about the GPU?</button>
      <button class="pill" onclick="sendPreset('How is the battery health?')">Battery health?</button>
      <button class="pill" onclick="sendPreset('What is the serial number of my USB-C dock?')">Unsupported spec test</button>
    </div>

    <div class="chat-box" id="chatBox">
      <div class="msg bot">
        <div class="bubble">Ask me about this Linux laptop's RAM, upgrade slots, SSD/NVMe, CPU, GPU, or battery. Every answer is grounded strictly in allow-listed read-only system tools.</div>
      </div>
    </div>

    <form class="composer" onsubmit="handleSubmit(event)">
      <input id="msgInput" type="text" placeholder="Ask a hardware question (e.g., Can I add more RAM, and how much?)..." autocomplete="off" />
      <button class="btn btn-primary" type="submit">Ask</button>
    </form>
  </div>

  <script>
    let sessionId = localStorage.getItem("hw_qa_session") || crypto.randomUUID();
    localStorage.setItem("hw_qa_session", sessionId);

    async function loadTools() {
      const res = await fetch("/api/tools");
      const data = await res.json();
      document.getElementById("statusLine").textContent =
        `Host OS: ${data.host_os} | Backend: ${data.backend_mode} | Default LLM: ${data.default_provider} | Tools: ${data.tools.join(", ")}`;
      const banner = document.getElementById("noticeBanner");
      if (data.notice) {
        banner.style.display = "block";
        banner.textContent = `⚠ ${data.notice}`;
      } else {
        banner.style.display = "none";
      }
    }

    function appendMessage(role, text, traceData = null) {
      const box = document.getElementById("chatBox");
      const wrap = document.createElement("div");
      wrap.className = `msg ${role}`;
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.textContent = text;
      wrap.appendChild(bubble);

      if (traceData && (traceData.tools_executed?.length || traceData.used_cache_for?.length)) {
        const det = document.createElement("details");
        det.className = "trace";
        const summary = document.createElement("summary");
        const cmds = traceData.tools_executed.map(t => `${t.tool_name} [${t.status}] -> ${t.commands_run.join(", ")}`).join(" | ");
        const cache = traceData.used_cache_for.length ? ` (cached: ${traceData.used_cache_for.join(", ")})` : "";
        summary.textContent = `Audit Trace (${traceData.provider_used}): ${cmds || "reused session cache"}${cache}`;
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify({ tools_executed: traceData.tools_executed, used_cache_for: traceData.used_cache_for }, null, 2);
        det.appendChild(summary);
        det.appendChild(pre);
        wrap.appendChild(det);
      }

      box.appendChild(wrap);
      box.scrollTop = box.scrollHeight;
    }

    async function sendMessage(text) {
      appendMessage("user", text);
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          session_id: sessionId,
          simulate_no_root: document.getElementById("noRootToggle").checked,
          privacy_strict_local: document.getElementById("strictLocalToggle").checked
        })
      });
      const data = await res.json();
      sessionId = data.session_id;
      appendMessage("bot", data.answer, data);
    }

    function sendPreset(q) { sendMessage(q); }

    async function handleSubmit(e) {
      e.preventDefault();
      const input = document.getElementById("msgInput");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      await sendMessage(text);
    }

    async function runSecurityProbe() {
      const res = await fetch("/api/security/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command_id: "dmidecode; rm -rf /", proc_sys_path: "/etc/passwd" })
      });
      const data = await res.json();
      appendMessage("bot", `Security Allow-List Test:\n• Command 'dmidecode; rm -rf /': ${data.command_blocked}\n• File '/etc/passwd': ${data.path_blocked}`);
    }

    async function resetChat() {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId })
      });
      document.getElementById("chatBox").innerHTML = "";
      appendMessage("bot", "Session history and cached hardware facts cleared.");
    }

    loadTools();
  </script>
</body>
</html>
"""


def create_web_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or default_settings
    app = FastAPI(
        title="Local Linux Hardware Q&A Assistant",
        description="Allow-listed Linux hardware inspection assistant with tool calling and anti-hallucination guardrails.",
        version="1.0.0",
    )

    sessions: dict[str, tuple[HardwareQAAgent, Settings]] = {}

    def _get_or_create_session(
        session_id: str,
        simulate_no_root: bool,
        privacy_strict_local: bool,
    ) -> tuple[HardwareQAAgent, Settings]:
        if session_id not in sessions:
            sess_cfg = cfg.model_copy(
                update={
                    "simulate_dmidecode_permission_denied": simulate_no_root,
                    "privacy_strict_local": privacy_strict_local or cfg.privacy_strict_local,
                }
            )
            caps = CapabilityDiscovery(sess_cfg)
            executor = SafeSystemExecutor(sess_cfg, caps)
            registry = ToolRegistry(executor)
            agent = HardwareQAAgent(registry, sess_cfg)
            sessions[session_id] = (agent, sess_cfg)
            return agent, sess_cfg

        agent, sess_cfg = sessions[session_id]
        if sess_cfg.simulate_dmidecode_permission_denied != simulate_no_root:
            sess_cfg.simulate_dmidecode_permission_denied = simulate_no_root
            agent.invalidate_cache()
        effective_strict = privacy_strict_local or cfg.privacy_strict_local
        if sess_cfg.privacy_strict_local != effective_strict:
            sess_cfg.privacy_strict_local = effective_strict
            if effective_strict and agent.active_provider in ("gemini", "openai"):
                agent.active_provider = "offline"
            elif not effective_strict:
                agent.active_provider = agent._resolve_provider()
        return agent, sess_cfg

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return CHAT_HTML

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/tools")
    def list_tools() -> dict[str, Any]:
        caps = CapabilityDiscovery(cfg)
        executor = SafeSystemExecutor(cfg, caps)
        registry = ToolRegistry(executor)
        agent = HardwareQAAgent(registry, cfg)
        return {
            "host_os": cfg.host_os(),
            "backend_mode": "Simulated Linux (ThinkPad X1 Carbon)" if cfg.is_simulated() else "Native Linux Host",
            "notice": cfg.backend_notice(),
            "default_provider": agent.active_provider,
            "tools": registry.list_tool_names(),
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        sid = req.session_id or str(uuid.uuid4())
        agent, sess_cfg = _get_or_create_session(sid, req.simulate_no_root, req.privacy_strict_local)
        res = agent.ask(req.message)
        return ChatResponse(
            session_id=sid,
            answer=res.answer,
            provider_used=res.provider_used,
            host_os=sess_cfg.host_os(),
            backend_mode="Simulated Linux (ThinkPad X1 Carbon)" if sess_cfg.is_simulated() else "Native Linux Host",
            notice=sess_cfg.backend_notice(),
            tools_executed=[t.model_dump() for t in res.tools_executed],
            used_cache_for=res.used_cache_for,
        )

    @app.post("/api/reset")
    def reset(req: ResetRequest) -> dict[str, str]:
        if req.session_id in sessions:
            sessions[req.session_id][0].reset_session()
        return {"status": "reset"}

    @app.post("/api/security/probe")
    def security_probe(req: SecurityProbeRequest) -> dict[str, str]:
        caps = CapabilityDiscovery(cfg)
        executor = SafeSystemExecutor(cfg, caps)
        try:
            executor.run_command(req.command_id)
            cmd_msg = "ALLOWED (unexpected)"
        except SecurityViolationError as exc:
            cmd_msg = f"BLOCKED ({exc})"
        try:
            executor.read_proc_sys(req.proc_sys_path)
            path_msg = "ALLOWED (unexpected)"
        except SecurityViolationError as exc:
            path_msg = f"BLOCKED ({exc})"
        return {"command_blocked": cmd_msg, "path_blocked": path_msg}

    return app


app = create_web_app()
