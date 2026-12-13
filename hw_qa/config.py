"""Configuration settings for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import os
import platform
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables or .env."""

    model_config = SettingsConfigDict(env_prefix="HW_QA_", env_file=".env", extra="ignore")

    backend_mode: Literal["auto", "linux", "simulated"] = "auto"
    privacy_strict_local: bool = False
    llm_provider: Literal["auto", "ollama", "gemini", "openai", "offline"] = "auto"

    # Local LLM (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Optional Cloud LLMs
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("HW_QA_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_model: str = "gemini-3.5-flash-lite"

    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("HW_QA_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_model: str = "gpt-4o-mini"

    # Execution & privilege handling
    allow_sudo_dmidecode: bool = True
    command_timeout_seconds: float = 5.0
    simulate_dmidecode_permission_denied: bool = False

    def is_simulated(self) -> bool:
        if self.backend_mode == "simulated":
            return True
        if self.backend_mode == "linux":
            return False
        # On non-Linux hosts or cloud PaaS containers (e.g. Render), default to the ThinkPad laptop fixture
        if os.getenv("RENDER"):
            return True
        return platform.system().lower() != "linux"

    def host_os(self) -> str:
        sys_name = platform.system()
        if sys_name == "Darwin":
            return "macOS"
        if sys_name == "Linux" and os.getenv("RENDER"):
            return "Linux (Render Container)"
        return sys_name or "Unknown"

    def backend_notice(self) -> str | None:
        if not self.is_simulated():
            return None
        sys_name = platform.system()
        if sys_name == "Darwin":
            return (
                "You are on macOS, NOT a Linux machine. Linux tools (lscpu, lsblk, free, lspci, dmidecode, /proc, /sys) "
                "do not exist on macOS — showing Simulated Linux (ThinkPad X1 Carbon) sample outputs."
            )
        if os.getenv("RENDER"):
            return (
                "Running in a Render cloud container (not a physical Linux laptop) — "
                "showing Simulated Linux (ThinkPad X1 Carbon) sample outputs."
            )
        return "Simulated Linux mode active — showing ThinkPad X1 Carbon sample outputs instead of host hardware."


settings = Settings()
