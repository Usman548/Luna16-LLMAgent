from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_env_file() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "checkpoints"


@dataclass
class AgentConfig:
    """Runtime configuration for the MRI workflow agent."""

    llm_model: str = field(default_factory=lambda: os.getenv("MRI_AGENT_LLM_MODEL", "gpt-4o-mini"))
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL"))
    llm_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    max_planning_retries: int = 3
    max_execution_steps: int = 20
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    model_dir: Path = field(default_factory=lambda: DEFAULT_MODEL_DIR)
    device: str = field(default_factory=lambda: os.getenv("MRI_AGENT_DEVICE", "cpu"))
    use_llm: bool = field(default_factory=lambda: os.getenv("MRI_AGENT_USE_LLM", "true").lower() == "true")

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
