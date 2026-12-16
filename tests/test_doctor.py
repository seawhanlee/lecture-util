from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from lecture_util import credentials, doctor
from lecture_util.cli import app
from lecture_util.errors import LectureUtilError


@pytest.fixture
def unavailable_storage(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        credentials, "_backend",
        Mock(side_effect=LectureUtilError(
            "OS credential storage is unavailable. Set OPENAI_API_KEY.",
        )),
    )
    monkeypatch.setattr("lecture_util.configuration.load_config", lambda **kwargs: None)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None if name == "nvidia-smi" else f"/bin/{name}")
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(doctor.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: object())


def test_doctor_continues_local_checks_without_secret_service(unavailable_storage):
    checks = {check.name: check for check in doctor.run_checks()}
    assert "TypeSafe Jev" not in checks
    assert checks["platform"].ok
    assert checks["faster-whisper"].ok
    assert "NVIDIA GPU" in checks


def test_doctor_cli_reports_storage_failure_without_traceback(unavailable_storage):
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "TypeSafe Jev" not in result.output
    assert "faster-whisper" in result.output
    assert "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("has_openai_key", [False, True])
def test_doctor_checks_openai_without_secret_service(unavailable_storage, monkeypatch, has_openai_key):
    config = SimpleNamespace(
        transcription_provider="openai", openai_transcription_model="gpt-4o-transcribe",
    )
    monkeypatch.setattr("lecture_util.configuration.load_config", lambda **kwargs: config)
    # Exercise credential lookup without making requests or loading local models.
    monkeypatch.setattr("lecture_util.api_transcription.preflight_openai", credentials.resolve_api_key)
    def pdf_spec_only(name):
        assert name in {"pypdfium2", "PIL"}, "must not load local models"
        return object()
    local_probe = Mock(side_effect=pdf_spec_only)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", local_probe)
    if has_openai_key:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    checks = {check.name: check for check in doctor.run_checks()}
    assert "TypeSafe Jev" not in checks
    if has_openai_key:
        assert checks["OpenAI transcription"].ok
    else:
        assert not checks["Transcription configuration"].ok
    assert all(call.args[0] in {"pypdfium2", "PIL"} for call in local_probe.call_args_list)


@pytest.mark.parametrize("env_var", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_doctor_checks_gemini_with_env_key_zero_network(unavailable_storage, monkeypatch, env_var):
    import httpx

    config = SimpleNamespace(
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    monkeypatch.setattr("lecture_util.configuration.load_config", lambda **kwargs: config)
    monkeypatch.setattr(httpx, "Client", Mock(side_effect=AssertionError("must not make network requests")))
    monkeypatch.setattr(doctor.subprocess, "run", Mock(side_effect=AssertionError("must not probe GPU")))

    def pdf_spec_only(name):
        assert name in {"pypdfium2", "PIL"}, "must not probe local Whisper backends"
        return object()

    local_probe = Mock(side_effect=pdf_spec_only)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", local_probe)
    monkeypatch.setenv(env_var, "test-gemini-key")

    checks = {check.name: check for check in doctor.run_checks()}
    assert checks["Gemini transcription"].ok
    assert checks["Gemini transcription"].detail == "gemini-transcribe-1; key available (no API request made)"
    assert "platform" not in checks
    assert "faster-whisper" not in checks
    assert "mlx-whisper" not in checks
    assert "NVIDIA GPU" not in checks
    assert all(call.args[0] in {"pypdfium2", "PIL"} for call in local_probe.call_args_list)


def test_doctor_checks_gemini_with_keyring_zero_network(unavailable_storage, monkeypatch):
    import httpx

    config = SimpleNamespace(
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    backend = Mock()
    backend.get_password.return_value = "keyring-gemini-key"
    monkeypatch.setattr(credentials, "_backend", lambda: backend)
    monkeypatch.setattr("lecture_util.configuration.load_config", lambda **kwargs: config)
    monkeypatch.setattr(httpx, "Client", Mock(side_effect=AssertionError("must not make network requests")))
    monkeypatch.setattr(doctor.subprocess, "run", Mock(side_effect=AssertionError("must not probe GPU")))

    def pdf_spec_only(name):
        assert name in {"pypdfium2", "PIL"}, "must not probe local Whisper backends"
        return object()

    local_probe = Mock(side_effect=pdf_spec_only)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", local_probe)

    checks = {check.name: check for check in doctor.run_checks()}
    assert checks["Gemini transcription"].ok
    assert checks["Gemini transcription"].detail == "gemini-transcribe-1; key available (no API request made)"
    backend.get_password.assert_called_once_with(credentials.SERVICE, credentials.GEMINI_ACCOUNT)
    assert "platform" not in checks
    assert all(call.args[0] in {"pypdfium2", "PIL"} for call in local_probe.call_args_list)


@pytest.mark.parametrize("storage_unavailable", [True, False])
def test_doctor_checks_gemini_missing_key_fails_cleanly(unavailable_storage, monkeypatch, storage_unavailable):
    import httpx

    config = SimpleNamespace(
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    if not storage_unavailable:
        backend = Mock()
        backend.get_password.return_value = None
        monkeypatch.setattr(credentials, "_backend", lambda: backend)
    monkeypatch.setattr("lecture_util.configuration.load_config", lambda **kwargs: config)
    monkeypatch.setattr(httpx, "Client", Mock(side_effect=AssertionError("must not make network requests")))
    monkeypatch.setattr(doctor.subprocess, "run", Mock(side_effect=AssertionError("must not probe GPU")))

    def pdf_spec_only(name):
        assert name in {"pypdfium2", "PIL"}, "must not probe local Whisper backends"
        return object()

    local_probe = Mock(side_effect=pdf_spec_only)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", local_probe)

    checks = {check.name: check for check in doctor.run_checks()}
    assert "Gemini transcription" in checks
    assert not checks["Gemini transcription"].ok
    assert "platform" not in checks
    assert "faster-whisper" not in checks
    assert "NVIDIA GPU" not in checks
    assert all(call.args[0] in {"pypdfium2", "PIL"} for call in local_probe.call_args_list)

    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "Gemini transcription" in result.output
    assert "Traceback" not in result.output
