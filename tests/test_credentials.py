from unittest.mock import Mock

import pytest

from lecture_util import credentials
from lecture_util.errors import LectureUtilError


@pytest.fixture
def backend(monkeypatch):
    backend = Mock()
    backend.get_password.return_value = None
    monkeypatch.setattr(credentials, "_backend", lambda: backend)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    return backend


def test_environment_precedence(backend, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "  environment-key  ")
    assert credentials.resolve_api_key() == "environment-key"
    backend.get_password.assert_not_called()
    assert "environment-key" not in credentials.credential_status()


def test_register_keep_replace_delete(backend):
    credentials.save_api_key("  test-key  ")
    backend.set_password.assert_called_once_with("lecture-util", "openai-api-key", "test-key")
    credentials.save_api_key("")
    assert backend.set_password.call_count == 1
    backend.get_password.return_value = "test-key"
    assert credentials.resolve_api_key() == "test-key"
    credentials.save_api_key("new-key")
    credentials.save_api_key(None, delete=True)
    backend.delete_password.assert_called_once_with("lecture-util", "openai-api-key")


def test_missing_key_and_storage_failure(backend):
    with pytest.raises(LectureUtilError, match="missing"):
        credentials.resolve_api_key()
    backend.set_password.side_effect = RuntimeError("private-key")
    with pytest.raises(LectureUtilError) as error:
        credentials.save_api_key("private-key")
    assert "private-key" not in str(error.value)
    backend.get_password.side_effect = RuntimeError("private-key")
    with pytest.raises(LectureUtilError, match="Could not read"):
        credentials.resolve_api_key()


def test_environment_key_without_os_storage(monkeypatch):
    unavailable = Mock(side_effect=LectureUtilError("OS credential storage is unavailable"))
    monkeypatch.setattr(credentials, "_backend", unavailable)
    monkeypatch.setenv("OPENAI_API_KEY", "  environment-key  ")
    assert credentials.resolve_api_key() == "environment-key"
    unavailable.assert_not_called()


def test_unavailable_secret_service_guides_openai(monkeypatch):
    from keyring.backends import SecretService

    monkeypatch.setattr(credentials.sys, "platform", "linux")
    monkeypatch.setattr(SecretService, "Keyring", lambda: Mock(priority=0))
    with pytest.raises(LectureUtilError) as error:
        credentials._backend()
    assert "WSL" in str(error.value)
    assert "OPENAI_API_KEY" in str(error.value)
    assert "GEMINI_API_KEY" in str(error.value)


def test_gemini_environment_precedence(backend, monkeypatch):
    backend.get_password.return_value = "stored-gemini-key"
    monkeypatch.setenv("GOOGLE_API_KEY", "  google-env-key  ")
    assert credentials.resolve_api_key("gemini") == "google-env-key"
    backend.get_password.assert_not_called()
    status = credentials.credential_status("gemini")
    assert "GOOGLE_API_KEY" in status
    assert "google-env-key" not in status

    monkeypatch.setenv("GEMINI_API_KEY", "  gemini-env-key  ")
    assert credentials.resolve_api_key("gemini") == "gemini-env-key"
    backend.get_password.assert_not_called()
    status = credentials.credential_status("gemini")
    assert "GEMINI_API_KEY" in status
    assert "gemini-env-key" not in status


def test_gemini_register_keep_replace_delete_and_status(backend):
    assert credentials.credential_status("gemini") == "No Gemini key registered."
    credentials.save_api_key("  gemini-key  ", provider="gemini")
    backend.set_password.assert_called_once_with("lecture-util", "gemini-api-key", "gemini-key")
    credentials.save_api_key("", provider="gemini")
    assert backend.set_password.call_count == 1
    backend.get_password.return_value = "gemini-key"
    assert credentials.resolve_api_key("gemini") == "gemini-key"
    assert credentials.credential_status("gemini") == "Gemini key registered."
    credentials.save_api_key("new-gemini-key", provider="gemini")
    credentials.save_api_key(None, delete=True, provider="gemini")
    backend.delete_password.assert_called_once_with("lecture-util", "gemini-api-key")


def test_gemini_missing_key_and_secret_redaction(backend):
    with pytest.raises(LectureUtilError, match="GEMINI_API_KEY") as missing:
        credentials.resolve_api_key("gemini")
    assert "Gemini API key is missing" in str(missing.value)
    backend.set_password.side_effect = RuntimeError("super-secret-gemini")
    with pytest.raises(LectureUtilError) as error:
        credentials.save_api_key("super-secret-gemini", provider="gemini")
    assert "super-secret-gemini" not in str(error.value)
    backend.get_password.side_effect = RuntimeError("super-secret-gemini")
    with pytest.raises(LectureUtilError, match="Could not read") as read_error:
        credentials.resolve_api_key("gemini")
    assert "super-secret-gemini" not in str(read_error.value)
    status = credentials.credential_status("gemini")
    assert "Could not read" in status
    assert "super-secret-gemini" not in status


def test_gemini_environment_key_without_os_storage(monkeypatch):
    unavailable = Mock(side_effect=LectureUtilError("OS credential storage is unavailable"))
    monkeypatch.setattr(credentials, "_backend", unavailable)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "  google-fallback-key  ")
    assert credentials.resolve_api_key("gemini") == "google-fallback-key"
    unavailable.assert_not_called()


def test_unsupported_credential_provider():
    with pytest.raises(LectureUtilError, match="Unsupported credential provider"):
        credentials.resolve_api_key("unknown")
