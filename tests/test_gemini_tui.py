from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from textual.widgets import Checkbox, Input, Label, Select

from lecture_util.configuration import AppConfig
from lecture_util.errors import LectureUtilError
from lecture_util.form_ui import TranscriptionSettings
from lecture_util.models import RunOptions
from lecture_util.onboarding import OnboardingApp
from lecture_util.tui import LectureSetupApp
from lecture_util.vault import COURSES_DIRECTORY

URL = "https://example.com/a.m3u8"


@pytest.fixture
def config(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / COURSES_DIRECTORY / "Course" / "Lectures").mkdir(parents=True)
    monkeypatch.setattr(
        "lecture_util.credentials._backend",
        Mock(side_effect=AssertionError("No real key store in tests")),
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    return AppConfig(vault, tmp_path / "videos", "2026-08-31", transcription_provider="local")


def gemini_run_options(config: AppConfig) -> RunOptions:
    return RunOptions(
        URL, "Course", "2026-09-07", "Title", None, None,
        "large-v3", "ko", "auto", "Prompt", False,
        semester_start=config.semester_start,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )


def test_onboarding_switch_to_gemini_loads_status_and_saves_key(config):
    async def scenario():
        status = Mock(side_effect=lambda provider="openai": f"{provider} status loaded")
        with (
            patch("lecture_util.credentials.credential_status", status),
            patch("lecture_util.credentials.save_api_key") as save,
        ):
            app = OnboardingApp(config)
            async with app.run_test(size=(110, 40)) as pilot:
                assert app.query_one("#local-transcription").display
                assert not app.query_one("#api-transcription").display
                assert not app.query_one("#gemini-transcription").display
                status.assert_not_called()

                app.query_one("#transcription-provider", Select).value = "gemini"
                await pilot.pause()

                assert not app.query_one("#local-transcription").display
                assert not app.query_one("#api-transcription").display
                assert app.query_one("#gemini-transcription").display
                assert app.query_one("#gemini-api-key", Input).password
                assert "gemini status loaded" in str(
                    app.query_one("#gemini-api-key-status", Label).render()
                )
                assert "SRT" in str(
                    app.query_one("#gemini-transcription-output", Label).render()
                )
                assert app.query_one(TranscriptionSettings).preview() == "Gemini · gemini-transcribe-1"
                assert "Gemini · gemini-transcribe-1" in str(
                    app.query_one("#preview-content", Label).render()
                )
                status.assert_called_once_with("gemini")

                # Switching away and back does not re-query Gemini status.
                app.query_one("#transcription-provider", Select).value = "local"
                await pilot.pause()
                app.query_one("#transcription-provider", Select).value = "gemini"
                await pilot.pause()
                status.assert_called_once_with("gemini")

                app.query_one("#gemini-api-key", Input).value = "fake-gemini-key"
                await pilot.click("#save")

            save.assert_called_once_with("fake-gemini-key", delete=False, provider="gemini")
            assert app.return_value is not None
            assert app.return_value.transcription_provider == "gemini"
            assert app.return_value.gemini_transcription_model == "gemini-transcribe-1"
            assert "fake-gemini-key" not in json.dumps(app.return_value.to_dict())

    asyncio.run(scenario())


def test_onboarding_gemini_key_delete_and_cancel_without_save(config):
    gemini_config = replace(config, transcription_provider="gemini")

    async def scenario():
        with (
            patch("lecture_util.credentials.credential_status", return_value="Gemini key registered."),
            patch("lecture_util.credentials.save_api_key") as save,
        ):
            app = OnboardingApp(gemini_config)
            async with app.run_test(size=(110, 40)) as pilot:
                app.query_one("#delete-gemini-api-key", Checkbox).value = True
                await pilot.press("escape")
            assert app.return_value is None
            save.assert_not_called()

            app = OnboardingApp(gemini_config)
            async with app.run_test(size=(110, 40)) as pilot:
                app.query_one("#delete-gemini-api-key", Checkbox).value = True
                await pilot.click("#save")
            save.assert_called_once_with("", delete=True, provider="gemini")
            assert app.return_value is not None

    asyncio.run(scenario())


def test_onboarding_gemini_key_conflict_preserves_form_and_sets_error_field(config):
    gemini_config = replace(config, transcription_provider="gemini")

    async def scenario():
        with (
            patch("lecture_util.credentials.credential_status", return_value="Gemini key registered."),
            patch("lecture_util.credentials.save_api_key") as save,
        ):
            app = OnboardingApp(gemini_config)
            async with app.run_test(size=(110, 40)) as pilot:
                app.query_one("#gemini-api-key", Input).value = "replacement-key"
                app.query_one("#delete-gemini-api-key", Checkbox).value = True
                await pilot.click("#save")
                await pilot.pause()

                assert app.is_running
                assert app.error_field == "gemini-api-key"
                assert app.query_one("#gemini-api-key", Input).has_class("invalid")
                assert app.query_one("#gemini-api-key", Input).value == "replacement-key"
                assert app.query_one("#error", Label).display
                save.assert_not_called()
                await pilot.press("escape")
            assert app.return_value is None

    asyncio.run(scenario())


def test_onboarding_gemini_key_save_failure_preserves_form(config):
    gemini_config = replace(config, transcription_provider="gemini")

    async def scenario():
        with (
            patch("lecture_util.credentials.credential_status", return_value="No Gemini key registered."),
            patch("lecture_util.credentials.save_api_key", side_effect=LectureUtilError("Keyring locked")) as save,
        ):
            app = OnboardingApp(gemini_config)
            async with app.run_test(size=(110, 40)) as pilot:
                app.query_one("#gemini-api-key", Input).value = "secret-gemini-key"
                await pilot.click("#save")
                await pilot.pause()

                assert app.is_running
                assert app.error_field == "gemini-api-key"
                assert app.query_one("#gemini-api-key", Input).value == "secret-gemini-key"
                assert "Keyring locked" in str(app.query_one("#error", Label).render())
                await pilot.press("escape")
            assert app.return_value is None
            save.assert_called_once_with("secret-gemini-key", delete=False, provider="gemini")

    asyncio.run(scenario())


def test_lecture_form_selects_gemini_preview_and_tolerates_invalid_local_tuning(config):
    async def scenario():
        app = LectureSetupApp(config=config)
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one("#source", Input).value = URL
            app.query_one("#lecture-date", Input).value = "2026-09-07"
            app.query_one("#lecture-title", Input).value = "Gemini Lecture"
            # Introduce invalid local-only fields before switching to Gemini.
            app.query_one("#whisper-model", Input).value = ""
            app.query_one("#batch-size", Input).value = "not-an-int"
            app.query_one("#beam-size", Input).value = "bad"
            app.query_one("#transcription-provider", Select).value = "gemini"
            await pilot.pause()

            assert not app.query_one("#local-transcription").display
            assert not app.query_one("#api-transcription").display
            assert app.query_one("#gemini-transcription").display
            assert app.query_one(TranscriptionSettings).preview() == "Gemini · gemini-transcribe-1"
            assert "Gemini · gemini-transcribe-1" in str(
                app.query_one("#preview-content", Label).render()
            )
            # Lecture form does not expose credential input widgets.
            assert not list(app.query("#gemini-api-key"))

            options = app._build_options()
            assert options.transcription_provider == "gemini"
            assert options.gemini_transcription_model == "gemini-transcribe-1"
            assert options.whisper_model == config.whisper_model
            assert options.batch_size == config.batch_size
            assert options.beam_size == config.beam_size

    asyncio.run(scenario())


def test_lecture_form_restores_gemini_and_preflight_failure_highlights_provider(config):
    async def scenario():
        original = gemini_run_options(config)
        app = LectureSetupApp(config=config, initial=original)
        with patch("lecture_util.tui.preflight_run", side_effect=LectureUtilError("Gemini API key is missing.")):
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause()
                assert app.query_one("#transcription-provider", Select).value == "gemini"
                assert app.query_one("#gemini-transcription-model", Select).value == "gemini-transcribe-1"
                assert app.query_one("#gemini-transcription").display
                assert not app.query_one("#local-transcription").display
                assert not app.query_one("#api-transcription").display
                assert app.query_one(TranscriptionSettings).preview() == "Gemini · gemini-transcribe-1"

                restored = app._build_options()
                assert restored.transcription_provider == "gemini"
                assert restored.gemini_transcription_model == "gemini-transcribe-1"

                await pilot.press("ctrl+r")
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert app.is_running
                assert app.error_field == "transcription-provider"
                assert "Gemini API key is missing." in str(app.query_one("#error", Label).render())

    asyncio.run(scenario())
