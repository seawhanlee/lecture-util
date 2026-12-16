from __future__ import annotations

import json
import shutil
import wave
from dataclasses import replace
from io import StringIO
from unittest.mock import Mock

import httpx
import pytest
from rich.console import Console

from lecture_util import gemini_transcription as gemini
from lecture_util.errors import LectureUtilError
from lecture_util.models import (
    LecturePaths,
    LectureSource,
    RunOptions,
    Segment,
    Transcript,
    TranscriptionOptions,
)
from lecture_util.pipeline import (
    execute_run,
    preflight_preparation,
    preflight_run,
    run_lecture,
    transcription_cached,
    transcription_stage,
)
from lecture_util.recovery import load_request, save_request, transcription_options
from lecture_util.state import RunState, file_digest, lecture_id
from lecture_util.vault import COURSES_DIRECTORY


def audio_file(path, seconds: int = 1, amplitude: int = 1000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(int(amplitude).to_bytes(2, "little", signed=True) * (16000 * seconds))
    return path


def timed_gemini_response(text: str = "안녕하세요 강의입니다.") -> dict:
    words = [("안녕하세요", 0.0, 0.4), ("강의입니다.", 0.45, 0.95)]
    text_bytes = text.encode("utf-8")
    annotations = []
    cursor = 0
    for word, start, end in words:
        encoded = word.encode("utf-8")
        idx = text_bytes.find(encoded, cursor)
        annotations.append(
            {
                "type": "word_info",
                "text": word,
                "start_index": idx,
                "end_index": idx + len(encoded),
                "start_offset": f"{start:.3f}s",
                "end_offset": f"{end:.3f}s",
            }
        )
        cursor = idx + len(encoded)
    return {
        "status": "completed",
        "language": "ko",
        "steps": [
            {
                "type": "model_output",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": annotations,
                    }
                ],
            }
        ],
    }


def make_mock_client(counter: list[int], payload: dict | None = None):
    body = payload if payload is not None else timed_gemini_response()

    def handler(request: httpx.Request) -> httpx.Response:
        counter.append(1)
        return httpx.Response(200, json=body)

    return httpx.Client(
        base_url=gemini.GEMINI_API_BASE_URL,
        headers={"x-goog-api-key": "test-gemini-key"},
        transport=httpx.MockTransport(handler),
    )


def sample_run_options(url: str = "https://example.com/a.m3u8", *, source: LectureSource | None = None) -> RunOptions:
    return RunOptions(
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
        semester_start="2026-08-31",
        source=source,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )


def test_transcription_stage_dispatches_to_gemini_and_records_state(tmp_path, monkeypatch):
    paths = LecturePaths(tmp_path)
    audio_file(paths.audio)
    state = RunState(paths)
    calls: list[int] = []
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(calls))
    monkeypatch.setattr(
        "lecture_util.pipeline.transcribe_audio",
        Mock(side_effect=AssertionError("local transcription must not run")),
    )
    monkeypatch.setattr(
        "lecture_util.api_transcription.transcribe_openai",
        Mock(side_effect=AssertionError("openai transcription must not run")),
    )

    events = []
    transcript = transcription_stage(
        paths,
        state,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
        language="ko",
        device="cuda",
        progress=events.append,
    )

    assert len(calls) == 1
    assert transcript.engine == "gemini"
    assert transcript.requested_model == "gemini-transcribe-1"
    assert transcript.effective_model == "gemini-transcribe-1"
    assert transcript.has_timestamps
    assert any(
        event.stage == "transcription"
        and event.status == "start"
        and "gemini-transcribe-1" in event.message
        and "on gemini" in event.message
        for event in events
    )
    stage = state.data["stages"]["transcription"]
    assert stage["status"] == "complete"
    assert stage["backend_platform"] == "gemini"
    assert stage["requested_device"] == "gemini"
    assert stage["requested_model"] == "gemini-transcribe-1"
    assert stage["engine"] == "gemini"
    assert stage["options"] == {
        "provider": "gemini",
        "model": "gemini-transcribe-1",
        "language": "ko",
        "chunk_version": 1,
    }
    assert paths.transcript_json.is_file()
    assert paths.transcript_markdown.is_file()
    assert paths.transcript_srt.is_file()


def test_gemini_cache_reuses_across_platform_key_and_local_tuning_changes(tmp_path, monkeypatch):
    paths = LecturePaths(tmp_path)
    audio_file(paths.audio)
    state = RunState(paths)
    calls: list[int] = []
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(calls))
    monkeypatch.setattr("lecture_util.pipeline.platform.system", lambda: "Linux")
    monkeypatch.setattr("lecture_util.pipeline.platform.machine", lambda: "x86_64")

    first = transcription_stage(
        paths,
        state,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    assert len(calls) == 1

    # Switch platform, remove credentials, and alter all local Whisper tuning options.
    monkeypatch.setattr("lecture_util.pipeline.platform.system", lambda: "Darwin")
    monkeypatch.setattr("lecture_util.pipeline.platform.machine", lambda: "arm64")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        "lecture_util.credentials.resolve_api_key",
        Mock(side_effect=AssertionError("cached Gemini transcription must not need a key")),
    )
    monkeypatch.setattr(
        gemini,
        "_client",
        Mock(side_effect=AssertionError("cached Gemini transcription must not open HTTP client")),
    )

    options = TranscriptionOptions(
        model="turbo",
        language="auto",
        device="mlx",
        compute_type="int8",
        batch_size=8,
        beam_size=5,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    assert transcription_cached(paths, state, options)

    paths.transcript_markdown.unlink()
    paths.transcript_srt.unlink()
    second = transcription_stage(
        paths,
        state,
        model="turbo",
        device="cpu",
        compute_type="float32",
        batch_size=4,
        beam_size=3,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    assert second == first
    assert paths.transcript_markdown.is_file()
    assert paths.transcript_srt.is_file()


def test_gemini_cache_invalidates_on_language_provider_or_audio_change(tmp_path, monkeypatch):
    paths = LecturePaths(tmp_path)
    audio_file(paths.audio, amplitude=1000)
    state = RunState(paths)
    calls: list[int] = []
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(calls))

    transcription_stage(paths, state, transcription_provider="gemini", language="auto")
    assert len(calls) == 1

    base = TranscriptionOptions(transcription_provider="gemini", language="auto")
    assert transcription_cached(paths, state, base)
    assert not transcription_cached(paths, state, replace(base, language="ko"))
    assert not transcription_cached(paths, state, replace(base, transcription_provider="openai"))
    assert not transcription_cached(paths, state, TranscriptionOptions(transcription_provider="local"))
    assert not transcription_cached(
        paths, state, replace(base, gemini_transcription_model="other-model")
    )

    # Audio content change invalidates cached transcription.
    audio_file(paths.audio, amplitude=2000)
    assert not transcription_cached(paths, state, base)

    # Re-running triggers a fresh Gemini call; force also bypasses cache.
    transcription_stage(paths, state, transcription_provider="gemini", language="auto")
    assert len(calls) == 2
    transcription_stage(paths, state, transcription_provider="gemini", language="auto", force=True)
    assert len(calls) == 3


def test_preflight_and_video_only_skip_gemini_credentials(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / COURSES_DIRECTORY / "Course" / "Lectures").mkdir(parents=True)
    videos = tmp_path / "videos"
    cache = tmp_path / "cache"
    monkeypatch.setattr("lecture_util.vault.default_cache_root", lambda: cache)
    monkeypatch.setattr("lecture_util.pipeline.default_cache_root", lambda: cache)
    monkeypatch.setattr("lecture_util.media.require_executable", lambda name: name)
    monkeypatch.setattr(
        "lecture_util.transcription.detect_device",
        Mock(side_effect=AssertionError("must not inspect local GPU for gemini")),
    )

    # 1) video_only skips Gemini credentials entirely.
    monkeypatch.setattr(
        "lecture_util.gemini_transcription.preflight_gemini",
        Mock(side_effect=AssertionError("video_only must not check Gemini credentials")),
    )
    video_only_options = replace(sample_run_options(), video_only=True)
    preflight_run(video_only_options, vault, videos)

    # 2) Cached transcription skips Gemini credentials during preflight_preparation & preflight_run.
    original = audio_file(tmp_path / "lecture.wav")
    source = LectureSource("audio", str(original), file_digest(original))
    local_options = sample_run_options(str(original), source=source)
    paths = LecturePaths(cache / f"lecture-{lecture_id(source.cache_key)}")
    paths.root.mkdir(parents=True)
    shutil.copyfile(original, paths.audio)
    state = RunState(paths)
    state.data["source"] = {"kind": "audio", "location": str(original)}
    state.complete_stage("audio", input_sha256=source.content_hash, sha256=state.digest(paths.audio))
    calls: list[int] = []
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(calls))
    transcription_stage(
        paths,
        state,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
        language="ko",
    )
    assert len(calls) == 1

    # Now preflight_preparation and preflight_run must not invoke preflight_gemini.
    preflight_preparation(paths, state, transcription_options(local_options), force=False)
    preflight_run(local_options, vault, videos)

    # 3) When force=True or uncached, preflight_preparation DOES invoke preflight_gemini.
    missing_key = Mock(side_effect=LectureUtilError("Gemini API key is not configured."))
    monkeypatch.setattr("lecture_util.gemini_transcription.preflight_gemini", missing_key)
    with pytest.raises(LectureUtilError, match="Gemini API key"):
        preflight_preparation(paths, state, transcription_options(local_options), force=True)
    missing_key.assert_called_once()


def test_run_lecture_threads_gemini_model_to_transcribe_gemini(tmp_path, monkeypatch):
    original = audio_file(tmp_path / "lecture.wav")
    source = LectureSource("audio", str(original), file_digest(original))
    captured: list[TranscriptionOptions] = []

    def fake_transcribe_gemini(audio, options, *, force=False, progress=None):
        captured.append(options)
        return Transcript(
            "ko",
            1.0,
            "gemini",
            options.selected_model,
            options.selected_model,
            [Segment(0.0, 1.0, "테스트")],
            requested_options=options.to_dict(),
            effective_options={**options.to_dict(), "timestamps": True},
        )

    monkeypatch.setattr("lecture_util.gemini_transcription.preflight_gemini", lambda: None)
    monkeypatch.setattr("lecture_util.gemini_transcription.transcribe_gemini", fake_transcribe_gemini)
    monkeypatch.setattr("lecture_util.pipeline.extract_audio", shutil.copyfile)
    monkeypatch.setattr("lecture_util.media.require_executable", lambda name: name)

    summarizer = Mock()
    summarizer.name = "test"
    summarizer.model = "test"
    summarizer.reasoning_effort = None
    summarizer.generate.return_value = "### 핵심\n\n요약 본문"

    run_lecture(
        str(original),
        tmp_path / "cache",
        summarizer,
        source=source,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
        language="ko",
    )

    assert len(captured) == 1
    assert captured[0].transcription_provider == "gemini"
    assert captured[0].gemini_transcription_model == "gemini-transcribe-1"
    assert captured[0].language == "ko"


def test_full_gemini_run_request_save_resume_and_legacy_compatibility(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    notes = vault / COURSES_DIRECTORY / "Course" / "Lectures"
    notes.mkdir(parents=True)
    videos = tmp_path / "videos"
    cache = tmp_path / "cache"
    original = audio_file(tmp_path / "original.wav")
    original_bytes = original.read_bytes()
    source = LectureSource("audio", str(original), file_digest(original))
    selected = sample_run_options(str(original), source=source)

    calls: list[int] = []
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(calls))
    monkeypatch.setattr(gemini, "resolve_api_key", lambda provider="gemini": "fake-gemini-key")
    monkeypatch.setattr("lecture_util.pipeline.extract_audio", shutil.copyfile)
    monkeypatch.setattr(
        "lecture_util.pipeline.transcribe_audio",
        Mock(side_effect=AssertionError("no local inference")),
    )
    monkeypatch.setattr("lecture_util.media.require_executable", lambda name: name)
    monkeypatch.setattr("lecture_util.recovery.resolve_source", lambda url: source)

    summary = Mock()
    summary.name = "test"
    summary.model = "test"
    summary.reasoning_effort = None
    summary.generate.side_effect = LectureUtilError("summary failed")
    monkeypatch.setattr("lecture_util.pipeline.CodexSummarizer", lambda **kwargs: summary)

    output = Console(file=StringIO())
    with pytest.raises(LectureUtilError, match="summary failed"):
        execute_run(selected, vault_root=vault, video_root=videos, cache_root=cache, console=output)

    assert len(calls) == 1
    paths = LecturePaths(cache / f"lecture-{lecture_id(source.cache_key)}")
    request_data = json.loads((paths.root / "request.json").read_text(encoding="utf-8"))
    assert request_data["options"]["transcription_provider"] == "gemini"
    assert request_data["options"]["gemini_transcription_model"] == "gemini-transcribe-1"
    assert request_data["options"]["force"] is False
    assert paths.transcript_srt.is_file()

    # Delete generated markdown & SRT and remove credentials: resume must reuse cache without key.
    paths.transcript_markdown.unlink()
    paths.transcript_srt.unlink()
    monkeypatch.setattr(
        gemini,
        "resolve_api_key",
        Mock(side_effect=AssertionError("cached Gemini transcription needs no key")),
    )
    monkeypatch.setattr(
        gemini,
        "_client",
        Mock(side_effect=AssertionError("cached Gemini transcription must not call API")),
    )

    def summarize(developer, prompt, path):
        assert "안녕하세요 강의입니다." in path.read_text(encoding="utf-8")
        return "### 핵심\n\n강의 요약"

    summary.generate.side_effect = summarize
    restored, restored_vault, restored_videos = load_request(paths.root)
    assert restored.transcription_provider == "gemini"
    assert restored.gemini_transcription_model == "gemini-transcribe-1"
    assert transcription_options(restored).selected_model == "gemini-transcribe-1"

    execute_run(restored, vault_root=restored_vault, video_root=restored_videos, cache_root=cache, console=output)
    assert len(calls) == 1
    assert len(list(notes.rglob("*.md"))) == 2
    assert "안녕하세요 강의입니다." in next(notes.rglob("*전사.md")).read_text(encoding="utf-8")
    assert paths.transcript_srt.is_file()
    assert original.read_bytes() == original_bytes

    # Legacy request.json compatibility: missing gemini_transcription_model uses default.
    legacy = json.loads((paths.root / "request.json").read_text(encoding="utf-8"))
    del legacy["options"]["gemini_transcription_model"]
    (paths.root / "request.json").write_text(json.dumps(legacy), encoding="utf-8")
    loaded_legacy, _, _ = load_request(paths.root)
    assert loaded_legacy.transcription_provider == "gemini"
    assert loaded_legacy.gemini_transcription_model == "gemini-transcribe-1"

    # Legacy request.json lacking all provider fields still defaults cleanly to local.
    del legacy["options"]["transcription_provider"]
    del legacy["options"]["openai_transcription_model"]
    (paths.root / "request.json").write_text(json.dumps(legacy), encoding="utf-8")
    loaded_v1_like, _, _ = load_request(paths.root)
    assert loaded_v1_like.transcription_provider == "local"
    assert loaded_v1_like.gemini_transcription_model == "gemini-transcribe-1"


def test_save_and_load_request_preserves_gemini_options(tmp_path):
    url = "https://example.com/lecture.m3u8"
    vault = tmp_path / "vault"
    videos = tmp_path / "videos"
    options = sample_run_options(url)
    root = tmp_path / f"lecture-{lecture_id(url)}"

    save_request(root, replace(options, force=True), vault, videos)
    restored, restored_vault, restored_videos = load_request(root)
    assert restored == replace(options, force=False, materials_files=[])
    assert restored_vault == vault.resolve()
    assert restored_videos == videos.resolve()
    assert transcription_options(restored).transcription_provider == "gemini"
    assert transcription_options(restored).gemini_transcription_model == "gemini-transcribe-1"
