#!/usr/bin/env python3
from __future__ import annotations

from getpass import getpass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


DEFAULTS = {
    "ARE_ROOT": str(ROOT / "external" / "meta-agents-research-environments-main"),
    "AZURE_OPENAI_BASE_URL": "https://<your-resource>.services.ai.azure.com/openai/v1/",
    "AZURE_GPT55_DEPLOYMENT": "gpt-5.5",
    "CLAUDE_MODEL": "claude-sonnet-4-6",
    "DEEPSEEK_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "DEEPSEEK_MODEL": "deepseek-v4-pro",
    "GAIA2_SPLIT": "search",
    "GAIA2_LIMIT": "3",
    "GAIA2_CONCURRENCY": "1",
    "GAIA2_TIMEOUT": "900",
}


def load_env(path: Path) -> tuple[list[str], dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return lines, values


def set_value(lines: list[str], key: str, value: str) -> list[str]:
    replaced = False
    out: list[str] = []
    for line in lines:
        if line.startswith(f"{key}="):
            out.append(f"{key}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        if out and out[-1].strip():
            out.append("")
        out.append(f"{key}={value}")
    return out


def ask_text(label: str, current: str) -> str:
    suffix = f" [{current}]" if current else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or current


def ask_secret(label: str, current: str) -> str:
    hint = " [keep existing]" if current else " [blank to skip]"
    value = getpass(f"{label}{hint}: ").strip()
    return value or current


def main() -> None:
    lines, values = load_env(ENV_PATH)
    for key, default in DEFAULTS.items():
        values.setdefault(key, default)

    print("This updates .env without echoing API keys.")
    print("Press Enter to keep an existing/default value.\n")

    values["AZURE_OPENAI_API_KEY"] = ask_secret(
        "Azure OpenAI / Foundry API key",
        values.get("AZURE_OPENAI_API_KEY", ""),
    )
    values["AZURE_OPENAI_BASE_URL"] = ask_text(
        "Azure OpenAI base URL",
        values["AZURE_OPENAI_BASE_URL"],
    )
    values["AZURE_GPT55_DEPLOYMENT"] = ask_text(
        "Azure deployment name",
        values["AZURE_GPT55_DEPLOYMENT"],
    )

    values["ANTHROPIC_API_KEY"] = ask_secret(
        "Anthropic Claude API key",
        values.get("ANTHROPIC_API_KEY", ""),
    )
    values["CLAUDE_MODEL"] = ask_text("Claude model", values["CLAUDE_MODEL"])

    print("\nDeepSeek is optional. For DashScope, use DASHSCOPE_API_KEY as DEEPSEEK_API_KEY.")
    dashscope_current = values.get("DASHSCOPE_API_KEY") or values.get("DEEPSEEK_API_KEY", "")
    dashscope_key = ask_secret("DashScope API key for DeepSeek", dashscope_current)
    values["DASHSCOPE_API_KEY"] = dashscope_key
    values["DEEPSEEK_API_KEY"] = dashscope_key
    values["DEEPSEEK_BASE_URL"] = ask_text("DeepSeek base URL", values["DEEPSEEK_BASE_URL"])
    values["DEEPSEEK_MODEL"] = ask_text("DeepSeek model", values["DEEPSEEK_MODEL"])

    for key, value in values.items():
        lines = set_value(lines, key, value)

    ENV_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"\nUpdated {ENV_PATH}")


if __name__ == "__main__":
    main()
