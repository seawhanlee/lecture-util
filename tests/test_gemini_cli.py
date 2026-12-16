from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from lecture_util.cli import app as cli
from lecture_util.configuration import AppConfig
from lecture_util.models import RunOptions, Transcript
from lecture_util.recovery import save_request
from lecture_util.state import lecture_id
from lecture_util.vault import COURSES_DIRECTORY


@pytest.fixture
def gemini_config(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / COURSES_DIRECTORY / "Course" / "Lectures").mkdir(parents=True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        "lecture_util.credentials._backend",
        Mock(side_effect=AssertionError("No real key store in tests")),
    )
    return AppConfig(
        vault,
        tmp_path / "videos",
        "2026-08-31",
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )


@pytest.fixture
def local_config(gemini_config):
    return replace(gemini_config, transcription_provider="local")


RUN_BASE_ARGS = [
    "run",
    "https://example.com/a.m3u8",
    "--course",
    "Course",
    "--date",
    "2026-09-07",
    "--title",
    "Title",
]


def test_run_and_transcribe_inherit_saved_gemini_defaults(gemini_config, tmp_path):
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(cli, RUN_BASE_ARGS)
        assert result.exit_code == 0, result.output
        selected = run.call_args.args[0]
        assert selected.transcription_provider == "gemini"
        assert selected.gemini_transcription_model == "gemini-transcribe-1"

    fake_transcript = Transcript("ko", 1.0, "gemini", "gemini-transcribe-1", "gemini-transcribe-1", [])
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli.transcription_stage", return_value=fake_transcript
    ) as transcribe:
        result = CliRunner().invoke(cli, ["transcribe", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert transcribe.call_args.kwargs["transcription_provider"] == "gemini"
        assert transcribe.call_args.kwargs["gemini_transcription_model"] == "gemini-transcribe-1"


def test_run_and_transcribe_override_to_gemini_provider_and_model(local_config, tmp_path):
    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(
            cli,
            RUN_BASE_ARGS
            + ["--transcription-provider", "gemini", "--gemini-transcription-model", "gemini-transcribe-1"],
        )
        assert result.exit_code == 0, result.output
        selected = run.call_args.args[0]
        assert selected.transcription_provider == "gemini"
        assert selected.gemini_transcription_model == "gemini-transcribe-1"

    fake_transcript = Transcript("ko", 1.0, "gemini", "gemini-transcribe-1", "gemini-transcribe-1", [])
    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli.transcription_stage", return_value=fake_transcript
    ) as transcribe:
        result = CliRunner().invoke(
            cli,
            [
                "transcribe",
                str(tmp_path),
                "--transcription-provider",
                "gemini",
                "--gemini-transcription-model",
                "gemini-transcribe-1",
            ],
        )
        assert result.exit_code == 0, result.output
        assert transcribe.call_args.kwargs["transcription_provider"] == "gemini"
        assert transcribe.call_args.kwargs["gemini_transcription_model"] == "gemini-transcribe-1"


def test_run_can_override_away_from_saved_gemini_provider(gemini_config):
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(
            cli, RUN_BASE_ARGS + ["--transcription-provider", "local", "--device", "cpu"]
        )
        assert result.exit_code == 0, result.output
        assert run.call_args.args[0].transcription_provider == "local"
        assert run.call_args.args[0].device == "cpu"

        result = CliRunner().invoke(
            cli,
            RUN_BASE_ARGS + ["--transcription-provider", "openai", "--openai-transcription-model", "whisper-1"],
        )
        assert result.exit_code == 0, result.output
        assert run.call_args.args[0].transcription_provider == "openai"
        assert run.call_args.args[0].openai_transcription_model == "whisper-1"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--whisper-model", "turbo"),
        ("--device", "cpu"),
        ("--compute-type", "int8"),
        ("--batch-size", "4"),
        ("--beam-size", "default"),
    ],
)
def test_cli_rejects_local_flags_with_gemini_provider(local_config, tmp_path, flag, value):
    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(
            cli, RUN_BASE_ARGS + ["--transcription-provider", "gemini", flag, value]
        )
        assert result.exit_code != 0
        assert "only to local" in result.output
        run.assert_not_called()

    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli.transcription_stage"
    ) as transcribe:
        result = CliRunner().invoke(
            cli, ["transcribe", str(tmp_path), "--transcription-provider", "gemini", flag, value]
        )
        assert result.exit_code != 0
        assert "only to local" in result.output
        transcribe.assert_not_called()


@pytest.mark.parametrize("provider", ["local", "openai"])
def test_cli_rejects_gemini_model_with_non_gemini_provider(local_config, tmp_path, provider):
    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(
            cli,
            RUN_BASE_ARGS
            + ["--transcription-provider", provider, "--gemini-transcription-model", "gemini-transcribe-1"],
        )
        assert result.exit_code != 0
        assert "--gemini-transcription-model requires the gemini transcription provider." in result.output
        run.assert_not_called()

    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.cli.transcription_stage"
    ) as transcribe:
        result = CliRunner().invoke(
            cli,
            [
                "transcribe",
                str(tmp_path),
                "--transcription-provider",
                provider,
                "--gemini-transcription-model",
                "gemini-transcribe-1",
            ],
        )
        assert result.exit_code != 0
        assert "--gemini-transcription-model requires the gemini transcription provider." in result.output
        transcribe.assert_not_called()


def test_cli_rejects_openai_model_with_gemini_provider(gemini_config, tmp_path):
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(
            cli, RUN_BASE_ARGS + ["--openai-transcription-model", "gpt-4o-transcribe"]
        )
        assert result.exit_code != 0
        assert "--openai-transcription-model requires the openai transcription provider." in result.output
        run.assert_not_called()

    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli.transcription_stage"
    ) as transcribe:
        result = CliRunner().invoke(
            cli, ["transcribe", str(tmp_path), "--openai-transcription-model", "gpt-4o-transcribe"]
        )
        assert result.exit_code != 0
        assert "--openai-transcription-model requires the openai transcription provider." in result.output
        transcribe.assert_not_called()


def test_cli_help_documents_gemini_provider_and_model():
    env = {"COLUMNS": "160", "NO_COLOR": "1"}
    run_help = CliRunner().invoke(cli, ["run", "--help"], env=env)
    assert run_help.exit_code == 0
    assert "local, openai, or gemini" in " ".join(run_help.output.split())
    assert "--gemini-transcription-model" in run_help.output

    transcribe_help = CliRunner().invoke(cli, ["transcribe", "--help"], env=env)
    assert transcribe_help.exit_code == 0
    assert "local, openai, or gemini" in " ".join(transcribe_help.output.split())
    assert "--gemini-transcription-model" in transcribe_help.output


def test_cli_resume_preserves_gemini_without_loading_config(gemini_config, tmp_path):
    url = "https://example.com/a.m3u8"
    options = RunOptions(
        url=url,
        course="Course",
        lecture_date="2026-09-07",
        title="Title",
        llm_model=None,
        tags=None,
        whisper_model="large-v3",
        language="ko",
        device="auto",
        prompt="Prompt",
        force=False,
        semester_start=gemini_config.semester_start,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    root = tmp_path / f"lecture-{lecture_id(url)}"
    save_request(root, replace(options, force=True), gemini_config.vault_root, gemini_config.video_root)

    with patch("lecture_util.cli.load_config", side_effect=AssertionError("must not load defaults")), patch(
        "lecture_util.cli._execute_run"
    ) as run:
        result = CliRunner().invoke(cli, ["resume", str(root)])
        assert result.exit_code == 0, result.output
        assert run.call_args.args[0] == replace(options, materials_files=[])


def test_cli_gemini_standalone_cancel_exit_code(gemini_config, tmp_path):
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.cli.transcription_stage", side_effect=KeyboardInterrupt()
    ):
        result = CliRunner().invoke(cli, ["transcribe", str(tmp_path)])
        assert result.exit_code == 130


def test_cli_video_only_with_gemini_config_skips_credentials(gemini_config):
    with patch("lecture_util.cli.load_config", return_value=gemini_config), patch(
        "lecture_util.credentials.resolve_api_key",
        side_effect=AssertionError("video-only must not request Gemini credentials"),
    ), patch("lecture_util.cli._execute_download") as download:
        result = CliRunner().invoke(cli, RUN_BASE_ARGS + ["--video-only"])
        assert result.exit_code == 0, result.output
        download.assert_called_once()


def test_cli_rejects_unsupported_gemini_model_on_transcribe(local_config, tmp_path):
    with patch("lecture_util.cli.load_config", return_value=local_config), patch(
        "lecture_util.gemini_transcription.transcribe_gemini",
        side_effect=AssertionError("must not call Gemini API for invalid model"),
    ):
        result = CliRunner().invoke(
            cli,
            [
                "transcribe",
                str(tmp_path),
                "--transcription-provider",
                "gemini",
                "--gemini-transcription-model",
                "unsupported-model",
            ],
        )
        assert result.exit_code == 1
        assert "supported Gemini" in result.output
