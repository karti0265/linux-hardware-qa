# Local Linux Hardware Q&A Assistant (Problem 2)

A security-first conversational assistant (CLI + Web UI) that inspects a Linux laptop's hardware via **allow-listed, read-only system tools** (`lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `/proc`, `/sys`), normalizes raw output into validated JSON schemas, and answers multi-turn hardware questions without guessing or hallucinating.

> **Host OS Notice:** Linux tools (`lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `/proc`, `/sys`) exist only on Linux. When running on **macOS** or inside a **Render** cloud container (`HW_QA_BACKEND_MODE=auto`), the app explicitly notifies you that you are not on a physical Linux laptop and uses the **Simulated Linux (`ThinkPad X1 Carbon`)** fixture so every tool, parser, and safety guardrail can be demonstrated. On a real Linux laptop, it automatically runs the native Linux commands.

---

## Architecture

```text
User Question ("Can I add more RAM, and how much?")
        │
        ▼
[1. HardwareQAAgent]     ──▶ Multi-turn history + cached tool facts + strict anti-hallucination prompt
        │                    Supports Ollama (local), Gemini, OpenAI, or Offline Deterministic mode
        ▼
[2. ToolRegistry]        ──▶ Registers ONLY tools discovered via CapabilityDiscovery (`shutil.which` + `/proc`,`/sys`)
        │
        ▼
[3. SafeSystemExecutor]  ──▶ Strict command allow-list (`shell=False`), scalar regex validation,
        │                    path-traversal containment on `/proc` & `/sys`, non-interactive `sudo -n`
        ▼
[4. Output Parsers]      ──▶ Normalizes `lscpu` (text & `-J`), `lsblk -J`, `free -b`, `dmidecode`,
                             `lspci -vmm`, and `/sys/class/power_supply` into Pydantic models
```

---

## Project Structure

```text
linux-hardware-qa/
├── hw_qa/
│   ├── agent.py     # Multi-turn orchestrator (Ollama, Gemini, OpenAI, Offline) + cache
│   ├── cli.py       # Interactive Rich CLI chat (/tools, /debug, /simulate-no-root, /reset)
│   ├── config.py    # Pydantic Settings (HW_QA_* env vars) & host OS detection
│   ├── fixtures.py  # Realistic Linux ThinkPad X1 Carbon fixture for non-Linux hosts
│   ├── parsers.py   # Deterministic JSON/text normalizers & Pydantic hardware schemas
│   ├── safety.py    # Allow-list, parameter sanitizer, CapabilityDiscovery, SafeSystemExecutor
│   ├── tools.py     # Dynamic ToolRegistry & OpenAI/Ollama/Gemini tool declarations
│   └── web.py       # FastAPI web service & interactive Chat UI for local/Render use
├── deploy/
│   └── sudoers.hw-assistant.example  # Least-privilege /etc/sudoers.d/ drop-in for dmidecode
├── demo/
│   └── run_demo.py  # Automated multi-turn + non-root fallback + injection-block demo
├── tests/
│   └── test_hw_qa.py
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## Allow-Listed Tools

| Tool Name | Underlying Read-Only Source | Fallback if Root / Binary Missing |
| :--- | :--- | :--- |
| `get_cpu_info` | `lscpu` (supports text & `-J` JSON) | Tool hidden at startup if binary missing |
| `get_memory_summary` | `free -b` | `/proc/meminfo` (unprivileged) |
| `get_memory_upgrade_info` | `sudo -n dmidecode -t memory` | `/proc/meminfo` (`status="PARTIAL"`, refuses to guess slots/max RAM) |
| `get_storage_devices` | `lsblk -J -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN` | Tool hidden at startup if binary missing |
| `get_gpu_info` | `lspci -vmm` (+ optional `nvidia-smi`) | Tool hidden at startup if binary missing |
| `get_battery_health` | `/sys/class/power_supply/BAT0/*` | Tool hidden if no `BAT0` sysfs |
| `get_system_info` | `/sys/class/dmi/id/*` | `sudo -n dmidecode -t system` |

---

## Quickstart

```bash
cd /Users/kashyap_singh/Projects/linux-hardware-qa
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 1. Run test suite (8 tests)
pytest -v

# 2. Run automated multi-turn + permission-denied + security demo
python -m demo.run_demo

# 3. Start interactive CLI chat
python -m hw_qa.cli

# 4. Start Web Chat UI + REST API
uvicorn hw_qa.web:app --reload
```

Open **`http://127.0.0.1:8000/`** for the interactive Web Chat UI (with quick-question pills, expandable tool audit traces, **Simulate Non-Root** toggle, **Strict Local Privacy** toggle, and **Test Injection Block** button) or **`http://127.0.0.1:8000/docs`** for Swagger UI.

---

## Web API Endpoints (`hw_qa/web.py`)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /` | Interactive Web Chat UI |
| `GET /health` | Health check (`{"status": "ok"}`) |
| `GET /api/tools` | Host OS info, active notice, default LLM provider, and discovered tools |
| `POST /api/chat` | Multi-turn chat (`message`, `session_id`, `simulate_no_root`, `privacy_strict_local`) |
| `POST /api/reset` | Clear session history and cached hardware facts |
| `POST /api/security/probe` | Test allow-list rejection on unauthorized commands and file paths |

---

## Configuration (`.env`)

All settings in [`hw_qa/config.py`](./hw_qa/config.py) can be configured in `.env` (see [`.env.example`](./.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HW_QA_BACKEND_MODE` | `auto` | `auto` (native on Linux, ThinkPad fixture on macOS/Render), `linux`, or `simulated` |
| `HW_QA_PRIVACY_STRICT_LOCAL` | `false` | Set `true` to block cloud LLMs (`gemini`, `openai`) and allow only `ollama` or `offline` |
| `HW_QA_LLM_PROVIDER` | `auto` | `auto`, `ollama`, `gemini`, `openai`, or `offline` |
| `HW_QA_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `HW_QA_OLLAMA_MODEL` | `qwen2.5:7b` | Local Ollama model used for tool calling |
| `GEMINI_API_KEY` | `None` | Optional Google Gemini API key |
| `HW_QA_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model used for tool calling |
| `OPENAI_API_KEY` | `None` | Optional OpenAI API key |
| `HW_QA_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model used for tool calling |
| `HW_QA_ALLOW_SUDO_DMIDECODE` | `true` | Allow non-interactive `sudo -n dmidecode` |
| `HW_QA_COMMAND_TIMEOUT_SECONDS` | `5.0` | Timeout per OS command |

---

## Deploying to Render

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn hw_qa.web:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`
- **Environment Variables (optional):** `GEMINI_API_KEY=<your key>` (`RENDER=true` automatically uses the ThinkPad laptop fixture and shows the container notice).

---

## Key Safety & Engineering Choices

- **Zero Arbitrary Shell Execution:** LLMs select only fixed tool IDs mapped to static commands in `ALLOW_LISTED_COMMANDS` (`shell=False`, 5s timeout). Optional scalar parameters are validated against `^[a-zA-Z0-9._-]{1,32}$`.
- **Safe Privilege Separation:** Never run the assistant as `root`. `dmidecode` invokes non-interactive `sudo -n` paired with [`deploy/sudoers.hw-assistant.example`](./deploy/sudoers.hw-assistant.example). If root permission is unavailable, it falls back to `/proc/meminfo` and `/sys/class/dmi/id/*` and marks `status="PARTIAL"` so the LLM explicitly reports what cannot be verified instead of hallucinating.
- **Interactive CLI Commands:** Use `/simulate-no-root` inside `python -m hw_qa.cli` to toggle `dmidecode` permission denial live and observe the anti-hallucination fallback in action.
