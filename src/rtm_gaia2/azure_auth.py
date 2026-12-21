from __future__ import annotations

import os
from typing import Literal

AZURE_AI_SCOPE = "https://ai.azure.com/.default"


def azure_auth_mode() -> Literal["api_key", "aad"]:
    """Return the configured Azure auth mode.

    `auto` prefers Azure AD when no API key is present, otherwise keeps the
    current API-key behavior. This keeps old experiments reproducible.
    """

    mode = os.environ.get("AZURE_OPENAI_AUTH_MODE", "auto").strip().lower()
    if mode in {"aad", "entra", "token", "azure_ad"}:
        return "aad"
    if mode in {"api_key", "apikey", "key"}:
        return "api_key"
    if os.environ.get("AZURE_OPENAI_API_KEY", "").strip():
        return "api_key"
    return "aad"


def build_azure_openai_api_key_arg():
    """Return the `api_key` argument for OpenAI(...).

    For API-key auth this is a string. For Azure AD auth it is a callable token
    provider, matching the OpenAI SDK pattern:
    `api_key=get_bearer_token_provider(DefaultAzureCredential(), scope)`.
    """

    if azure_auth_mode() == "api_key":
        key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("AZURE_OPENAI_API_KEY is required for API-key auth.")
        return key

    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "Azure AD auth requires azure-identity. Install requirements.txt first."
        ) from exc
    return get_bearer_token_provider(DefaultAzureCredential(), AZURE_AI_SCOPE)


def get_azure_ad_token() -> str:
    """Return a fresh Azure AI bearer token for container/runtime use."""

    try:
        from azure.identity import DefaultAzureCredential
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "Azure AD auth requires azure-identity. Install requirements.txt first."
        ) from exc
    return DefaultAzureCredential().get_token(AZURE_AI_SCOPE).token


def resolve_azure_runtime_key() -> tuple[str, str]:
    """Return a bearer/API-key string suitable for OpenClaw's API_KEY env.

    OpenClaw/Node cannot receive a Python token provider callable, so for Azure
    AD we resolve one bearer token immediately and pass it through the container
    env as a normal Authorization bearer value.
    """

    explicit = os.environ.get("AZURE_OPENAI_RUNTIME_KEY", "").strip()
    if explicit:
        return explicit, "AZURE_OPENAI_RUNTIME_KEY"
    if azure_auth_mode() == "aad":
        return get_azure_ad_token(), "DefaultAzureCredential"
    key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
    if key:
        return key, "AZURE_OPENAI_API_KEY"
    return get_azure_ad_token(), "DefaultAzureCredential"
