"""API credentials kept outside settings and recovery artifacts."""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from keyring.backend import KeyringBackend

from lecture_util.errors import LectureUtilError

SERVICE = "lecture-util"
ACCOUNT = "openai-api-key"
GEMINI_ACCOUNT = "gemini-api-key"

_PROVIDERS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "openai": (ACCOUNT, "OpenAI", ("OPENAI_API_KEY",)),
    "gemini": (GEMINI_ACCOUNT, "Gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
}


def _provider_spec(provider: str) -> tuple[str, str, tuple[str, ...]]:
    spec = _PROVIDERS.get(provider)
    if spec is None:
        raise LectureUtilError(f"Unsupported credential provider: {provider}.")
    return spec


def _backend() -> KeyringBackend:
    # Select only OS-backed implementations; never accept a plaintext fallback.
    try:
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring
        elif sys.platform == "linux":
            from keyring.backends.SecretService import Keyring
        else:
            raise LectureUtilError("OS credential storage is supported on macOS and Linux.")
        backend = Keyring()
        if backend.priority <= 0:
            raise RuntimeError("unavailable")
        return backend
    except LectureUtilError:
        raise
    except Exception:
        raise LectureUtilError(
            "OS credential storage is unavailable. Unlock macOS Keychain or Linux Secret Service; "
            "on WSL or headless Linux, set OPENAI_API_KEY or GEMINI_API_KEY for transcription."
        ) from None


def stored_api_key(provider: str = "openai") -> str | None:
    account, label, _ = _provider_spec(provider)
    try:
        return _backend().get_password(SERVICE, account)
    except LectureUtilError:
        raise
    except Exception:
        raise LectureUtilError(f"Could not read the {label} key from OS credential storage.") from None


def resolve_api_key(provider: str = "openai") -> str:
    _, label, env_vars = _provider_spec(provider)
    for var in env_vars:
        env_key = os.environ.get(var, "").strip()
        if env_key:
            return env_key
    key = (stored_api_key(provider) or "").strip()
    if not key:
        raise LectureUtilError(
            f"{label} API key is missing. Register it with lecture-util config or set {env_vars[0]}."
        )
    return key


def save_api_key(value: str | None, *, delete: bool = False, provider: str = "openai") -> None:
    """Blank means keep; deletion must be explicitly selected by the user."""
    account, label, _ = _provider_spec(provider)
    if not delete and not (value and value.strip()):
        return
    try:
        backend = _backend()
        if delete:
            if backend.get_password(SERVICE, account) is not None:
                backend.delete_password(SERVICE, account)
        else:
            assert value is not None
            backend.set_password(SERVICE, account, value.strip())
    except LectureUtilError:
        raise
    except Exception:
        raise LectureUtilError(
            f"Could not update the {label} key in OS credential storage. Your settings were not saved."
        ) from None


def credential_status(provider: str = "openai") -> str:
    _, label, env_vars = _provider_spec(provider)
    for var in env_vars:
        if os.environ.get(var, "").strip():
            return f"{var} is set and takes precedence over the stored key."
    try:
        return f"{label} key registered." if stored_api_key(provider) else f"No {label} key registered."
    except LectureUtilError as error:
        return str(error)
