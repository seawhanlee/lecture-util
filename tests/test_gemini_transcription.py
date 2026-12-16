from __future__ import annotations

import base64
import json
import wave
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from lecture_util import gemini_transcription as gemini
from lecture_util.configuration import (
    AppConfig,
    GEMINI_TRANSCRIPTION_MODELS,
    TRANSCRIPTION_PROVIDERS,
    app_config_from_dict,
    validate_app_config,
    validate_provider_overrides,
    validate_transcription_options,
)
from lecture_util.errors import LectureUtilError, TranscriptionOptionError
from lecture_util.models import LecturePaths, Segment, TranscriptionOptions
from lecture_util.transcription import (
    load_transcript,
    preflight_transcription,
    restore_transcript_files,
    save_transcript,
)
from lecture_util.vault import COURSES_DIRECTORY


def audio_file(path, seconds=1, amplitude=1000, *, channels=1, rate=16000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(
            int(amplitude).to_bytes(2, "little", signed=True) * (rate * channels * seconds)
        )
    return path


def word_info_from_text(full_text: str, words_with_times: list[tuple[str, float, float]]) -> list[dict]:
    """Compute exact UTF-8 byte offsets for each word occurrence in full_text."""
    text_bytes = full_text.encode("utf-8")
    annotations: list[dict] = []
    cursor = 0
    for word, start, end in words_with_times:
        encoded = word.encode("utf-8")
        idx = text_bytes.find(encoded, cursor)
        assert idx != -1, f"Word {word!r} not found in {full_text!r} from byte {cursor}"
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
    return annotations


def steps_response(
    text: str,
    annotations: list[dict] | None = None,
    *,
    status: str = "completed",
    extra: dict | None = None,
) -> dict:
    content_item: dict = {"type": "text", "text": text}
    if annotations is not None:
        content_item["annotations"] = annotations
    payload: dict = {
        "status": status,
        "steps": [{"type": "model_output", "content": [content_item]}],
    }
    if extra:
        payload.update(extra)
    return payload


def outputs_response(text: str, annotations: list[dict] | None = None) -> dict:
    item: dict = {"type": "text", "text": text}
    if annotations is not None:
        item["annotations"] = annotations
    return {"status": "completed", "outputs": [item]}


@pytest.fixture
def options():
    return TranscriptionOptions(transcription_provider="gemini")


def make_mock_client(handler, *, api_key: str = "test-gemini-secret"):
    transport = httpx.MockTransport(handler)
    return httpx.Client(
        base_url=gemini.GEMINI_API_BASE_URL,
        headers={"x-goog-api-key": api_key},
        transport=transport,
    )


def test_preflight_gemini_zero_network_and_missing_key(monkeypatch):
    monkeypatch.setattr(gemini, "resolve_api_key", lambda provider="openai": "fake-key")
    monkeypatch.setattr(
        httpx, "Client", Mock(side_effect=AssertionError("preflight must not open network client"))
    )
    gemini.preflight_gemini()

    monkeypatch.setattr(
        "lecture_util.transcription.detect_device",
        Mock(side_effect=AssertionError("must not inspect GPU for gemini")),
    )
    assert preflight_transcription(TranscriptionOptions(transcription_provider="gemini")) == "gemini"

    monkeypatch.setattr(
        gemini,
        "resolve_api_key",
        Mock(side_effect=LectureUtilError("Gemini API key is missing.")),
    )
    with pytest.raises(LectureUtilError, match="missing"):
        gemini.preflight_gemini()


def test_request_payload_headers_and_language_mapping(tmp_path, monkeypatch):
    captured_requests: list[httpx.Request] = []
    text = "안녕하세요."
    anns = word_info_from_text(text, [("안녕하세요", 0.0, 0.8)])

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json=steps_response(text, anns))

    monkeypatch.setattr(gemini, "resolve_api_key", lambda provider="openai": "secret-api-key-123")
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(handler, api_key="secret-api-key-123"))

    audio = audio_file(tmp_path / "audio.wav", 1)

    # 1. auto omits language_codes
    auto_transcript = gemini.transcribe_gemini(
        audio, TranscriptionOptions(transcription_provider="gemini", language="auto")
    )
    assert auto_transcript.language == "unknown"
    req = captured_requests[-1]
    assert req.method == "POST"
    assert str(req.url) == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert "key=" not in str(req.url)
    assert req.headers["x-goog-api-key"] == "secret-api-key-123"
    body = json.loads(req.content.decode("utf-8"))
    assert body["model"] == "gemini-transcribe-1"
    assert body["store"] is False
    assert body["input"][0]["type"] == "audio"
    assert body["input"][0]["mime_type"] == "audio/wav"
    assert base64.b64decode(body["input"][0]["data"]).startswith(b"RIFF")
    tc = body["generation_config"]["transcription_config"]
    assert tc["mode"] == {"type": "verbatim", "timestamp_granularities": ["word"]}
    assert "language_codes" not in tc

    # 2. explicit language maps to BCP-47
    for code, expected_bcp47 in [
        ("ko", "ko-KR"),
        ("en", "en-US"),
        ("ja", "ja-JP"),
        ("zh", "zh-CN"),
        ("yue", "yue-Hant-HK"),
        ("la", "la"),  # unmapped falls back to normalized code
    ]:
        gemini.transcribe_gemini(
            audio,
            TranscriptionOptions(transcription_provider="gemini", language=code),
            force=True,
        )
        sent = json.loads(captured_requests[-1].content.decode("utf-8"))
        assert sent["generation_config"]["transcription_config"]["language_codes"] == [expected_bcp47]


def test_korean_utf8_byte_offsets_punctuation_and_cue_grouping(tmp_path, options, monkeypatch):
    # Multi-byte Korean characters + commas + sentence endings + quotes
    full_text = '안녕하세요, 반갑습니다. 오늘 "강의"를 시작합니다! 다음 내용은 무엇인가요?'
    words = [
        ("안녕하세요", 0.0, 0.4),
        ("반갑습니다", 0.45, 0.9),
        ("오늘", 1.0, 1.3),
        ("강의", 1.35, 1.6),
        ("를", 1.6, 1.7),
        ("시작합니다", 1.75, 2.2),
        ("다음", 2.3, 2.5),
        ("내용은", 2.55, 2.8),
        ("무엇인가요", 2.85, 3.2),
    ]
    anns = word_info_from_text(full_text, words)
    payload = steps_response(full_text, anns)

    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(lambda req: httpx.Response(200, json=payload)))
    paths = LecturePaths(tmp_path)
    audio_file(paths.audio, 4)
    events = []
    transcript = gemini.transcribe_gemini(
        paths.audio, replace(options, language="ko"), progress=events.append
    )
    assert transcript.has_timestamps
    assert transcript.engine == "gemini"
    assert transcript.requested_model == "gemini-transcribe-1"
    assert transcript.effective_model == "gemini-transcribe-1"
    assert transcript.language == "ko"
    assert transcript.segments == [
        Segment(0.0, 0.9, "안녕하세요, 반갑습니다."),
        Segment(1.0, 2.2, '오늘 "강의"를 시작합니다!'),
        Segment(2.3, 3.2, "다음 내용은 무엇인가요?"),
    ]
    assert any(event.phase == "upload" for event in events)
    assert events[-1].phase == "inference"
    assert events[-1].processed_seconds == 4.0

    # SRT and Markdown save & restore work cleanly
    save_transcript(transcript, paths.transcript_json, paths.transcript_markdown, paths.transcript_srt)
    assert paths.transcript_srt.exists()
    srt_text = paths.transcript_srt.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:00,900\n안녕하세요, 반갑습니다." in srt_text
    assert '00:00:01,000 --> 00:00:02,200\n오늘 "강의"를 시작합니다!' in srt_text
    assert load_transcript(paths.transcript_json) == transcript
    paths.transcript_srt.unlink()
    restore_transcript_files(transcript, paths.transcript_markdown, paths.transcript_srt)
    assert paths.transcript_srt.exists()


def test_cue_splitting_on_pauses_cjk_punctuation_duration_and_length(tmp_path, options, monkeypatch):
    # 1. Pause gap >= 0.8s splits cue without punctuation
    text_pause = "첫번째 단어 두번째 단어"
    anns_pause = word_info_from_text(
        text_pause,
        [("첫번째", 0.0, 0.4), ("단어", 0.45, 0.8), ("두번째", 1.7, 2.0), ("단어", 2.05, 2.4)],
    )
    # 2. CJK sentence punctuation without spaces (。？！)
    text_cjk = "こんにちは。今日は講義です！"
    anns_cjk = word_info_from_text(
        text_cjk,
        [("こんにちは", 0.0, 0.5), ("今日は講義です", 0.6, 1.5)],
    )
    # 3. Cue duration >= 6.0s
    dur_words = [(f"w{i}", float(i), float(i) + 0.9) for i in range(9)]
    text_dur = " ".join(w for w, _, _ in dur_words)
    anns_dur = word_info_from_text(text_dur, dur_words)
    # 4. Cue length >= 80 chars
    long_words = [(f"word{i:02d}abcdef", i * 0.1, i * 0.1 + 0.09) for i in range(10)]
    text_len = " ".join(w for w, _, _ in long_words)
    anns_len = word_info_from_text(text_len, long_words)

    responses = iter(
        [
            steps_response(text_pause, anns_pause),
            steps_response(text_cjk, anns_cjk),
            steps_response(text_dur, anns_dur),
            steps_response(text_len, anns_len),
        ]
    )
    monkeypatch.setattr(
        gemini, "_client", lambda: make_mock_client(lambda req: httpx.Response(200, json=next(responses)))
    )
    audio = audio_file(tmp_path / "audio.wav", 10)

    t_pause = gemini.transcribe_gemini(audio, options, force=True)
    assert t_pause.segments == [
        Segment(0.0, 0.8, "첫번째 단어"),
        Segment(1.7, 2.4, "두번째 단어"),
    ]

    t_cjk = gemini.transcribe_gemini(audio, options, force=True)
    assert t_cjk.segments == [
        Segment(0.0, 0.5, "こんにちは。"),
        Segment(0.6, 1.5, "今日は講義です！"),
    ]

    t_dur = gemini.transcribe_gemini(audio, options, force=True)
    assert len(t_dur.segments) >= 2
    assert all((s.end - s.start) <= 6.0 for s in t_dur.segments)

    t_len = gemini.transcribe_gemini(audio, options, force=True)
    assert len(t_len.segments) >= 2
    assert all(len(s.text) <= 80 for s in t_len.segments)


def test_outputs_fallback_numeric_offsets_and_word_text_fallback(tmp_path, options, monkeypatch):
    # Beta outputs[] format + numeric float/int offsets + missing start_index/end_index
    payload = outputs_response(
        "Hello world.",
        [
            {"type": "word_info", "word": "Hello", "start_offset": 0, "end_offset": 0.4},
            {"type": "word_info", "word": "world.", "start_offset": 0.5, "end_offset": 1.3},
        ],
    )
    monkeypatch.setattr(
        gemini, "_client", lambda: make_mock_client(lambda req: httpx.Response(200, json=payload))
    )
    audio = audio_file(tmp_path / "audio.wav", 1)
    transcript = gemini.transcribe_gemini(audio, options)
    # 1.3s is within duration + 1.0 (2.0s) and gets clamped to chunk duration (1.0s)
    assert transcript.segments == [Segment(0.0, 1.0, "Hello world.")]
    assert transcript.has_timestamps


def test_client_sets_base_url_and_api_key_header(monkeypatch):
    monkeypatch.setattr(gemini, "resolve_api_key", lambda provider="openai": "my-gemini-key")
    client = gemini._client()
    try:
        assert str(client.base_url) == gemini.GEMINI_API_BASE_URL
        assert client.headers["x-goog-api-key"] == "my-gemini-key"
    finally:
        client.close()


def test_mid_codepoint_byte_offset_falls_back_to_word_text(tmp_path, options, monkeypatch):
    # Byte index 1 cuts inside 3-byte UTF-8 Korean character '안' -> fallback to word text
    payload = {
        "status": "completed",
        "steps": [
            {"type": "user_input", "content": [{"type": "audio"}]},
            {
                "type": "model_output",
                "content": [
                    {
                        "type": "text",
                        "text": "안녕",
                        "annotations": [
                            {
                                "type": "word_info",
                                "text": "안녕",
                                "start_index": 0,
                                "end_index": 1,
                                "start_offset": "0.0s",
                                "end_offset": "0.5s",
                            }
                        ],
                    }
                ],
            },
        ],
    }
    monkeypatch.setattr(
        gemini, "_client", lambda: make_mock_client(lambda req: httpx.Response(200, json=payload))
    )
    transcript = gemini.transcribe_gemini(audio_file(tmp_path / "audio.wav", 1), options)
    assert transcript.segments == [Segment(0.0, 0.5, "안녕")]
    assert transcript.has_timestamps


def test_untimed_fallback_and_mixed_chunk_normalization(tmp_path, options, monkeypatch):
    monkeypatch.setattr(gemini, "CHUNK_SECONDS", 1)
    paths = LecturePaths(tmp_path)
    audio_file(paths.audio, 1)

    # Single chunk without word_info -> untimed transcript
    monkeypatch.setattr(
        gemini,
        "_client",
        lambda: make_mock_client(lambda req: httpx.Response(200, json=steps_response("타임스탬프 없는 전사"))),
    )
    untimed = gemini.transcribe_gemini(paths.audio, options)
    assert not untimed.has_timestamps
    assert untimed.effective_options["timestamps"] is False
    assert untimed.segments == [Segment(None, None, "타임스탬프 없는 전사")]
    paths.transcript_srt.write_text("stale srt", encoding="utf-8")
    save_transcript(untimed, paths.transcript_json, paths.transcript_markdown, paths.transcript_srt)
    assert not paths.transcript_srt.exists()
    assert "00:00" not in paths.transcript_markdown.read_text(encoding="utf-8")

    # Multi-chunk where chunk 1 has timestamps and chunk 2 lacks timestamps -> normalize untimed
    audio2 = audio_file(tmp_path / "two.wav", 2)
    chunk1 = steps_response("첫번째.", word_info_from_text("첫번째.", [("첫번째", 0.0, 0.8)]))
    chunk2 = steps_response("두번째.")  # no word_info
    queue = iter([chunk1, chunk2])
    monkeypatch.setattr(
        gemini,
        "_client",
        lambda: make_mock_client(lambda req: httpx.Response(200, json=next(queue))),
    )
    mixed = gemini.transcribe_gemini(audio2, options)
    assert not mixed.has_timestamps
    assert mixed.effective_options["timestamps"] is False
    assert mixed.segments == [Segment(None, None, "첫번째."), Segment(None, None, "두번째.")]


def test_multichunk_offset_stitching_resume_invalidation_force_and_corrupt_cache(
    tmp_path, options, monkeypatch
):
    monkeypatch.setattr(gemini, "CHUNK_SECONDS", 1)
    audio = audio_file(tmp_path / "audio.wav", 3)
    calls = 0

    def failing_second(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            return httpx.Response(400, json={"error": {"message": "bad chunk"}})
        return httpx.Response(
            200,
            json=steps_response("안녕.", word_info_from_text("안녕.", [("안녕", 0.0, 0.9)])),
        )

    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(failing_second))
    with pytest.raises(LectureUtilError, match="HTTP 400"):
        gemini.transcribe_gemini(audio, options)
    assert len(list((tmp_path / "gemini-chunks").rglob("*.json"))) == 1

    # Resume reuses chunk 0 and only requests chunks 1 and 2
    resume_calls = 0

    def succeed(request: httpx.Request) -> httpx.Response:
        nonlocal resume_calls
        resume_calls += 1
        return httpx.Response(
            200,
            json=steps_response("안녕.", word_info_from_text("안녕.", [("안녕", 0.0, 0.9)])),
        )

    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(succeed))
    result = gemini.transcribe_gemini(audio, options)
    assert resume_calls == 2
    assert [(s.start, s.end) for s in result.segments] == [(0.0, 0.9), (1.0, 1.9), (2.0, 2.9)]

    # Fully cached run does not even instantiate client
    monkeypatch.setattr(
        gemini, "_client", Mock(side_effect=AssertionError("cached chunks must not call API"))
    )
    cached_again = gemini.transcribe_gemini(audio, options)
    assert cached_again == result

    # Corrupt chunk cache raises error advising --force
    record = next((tmp_path / "gemini-chunks").rglob("00000.json"))
    data = json.loads(record.read_text(encoding="utf-8"))
    data["response"]["steps"][0]["content"][0]["text"] = "tampered"
    record.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LectureUtilError, match="--force"):
        gemini.transcribe_gemini(audio, options)

    # --force clears chunk cache and re-runs all 3 chunks
    resume_calls = 0
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(succeed))
    gemini.transcribe_gemini(audio, options, force=True)
    assert resume_calls == 3

    # Changing language or audio content invalidates chunk cache
    resume_calls = 0
    gemini.transcribe_gemini(audio, replace(options, language="ko"))
    assert resume_calls == 3
    audio_file(audio, 3, amplitude=2000)
    resume_calls = 0
    gemini.transcribe_gemini(audio, options)
    assert resume_calls == 3


@pytest.mark.parametrize("status,expected_calls", [
    (400, 1),
    (401, 1),
    (403, 1),
    (404, 1),
    (408, 3),
    (409, 3),
    (429, 3),
    (500, 3),
    (503, 3),
])
def test_http_retry_failfast_and_secret_redaction(
    tmp_path, options, monkeypatch, status, expected_calls
):
    secret = "AIzaSy-SUPER-SECRET-KEY"
    raw_body_secret = "private-raw-response-body"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, text=f"{raw_body_secret} {secret}")

    sleep_mock = Mock()
    monkeypatch.setattr(gemini.time, "sleep", sleep_mock)
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(handler, api_key=secret))

    with pytest.raises(LectureUtilError) as caught:
        gemini.transcribe_gemini(audio_file(tmp_path / "audio.wav"), options)
    assert calls == expected_calls
    assert secret not in str(caught.value)
    assert raw_body_secret not in str(caught.value)
    if expected_calls == 3:
        assert [c.args[0] for c in sleep_mock.call_args_list] == [1, 2]
    else:
        sleep_mock.assert_not_called()


def test_network_timeout_retries_and_redaction(tmp_path, options, monkeypatch):
    secret = "AIzaSy-NETWORK-SECRET"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout(f"timeout with {secret}", request=request)

    sleep_mock = Mock()
    monkeypatch.setattr(gemini.time, "sleep", sleep_mock)
    monkeypatch.setattr(gemini, "_client", lambda: make_mock_client(handler, api_key=secret))

    with pytest.raises(LectureUtilError, match="timed out") as caught:
        gemini.transcribe_gemini(audio_file(tmp_path / "audio.wav"), options)
    assert calls == 3
    assert secret not in str(caught.value)
    assert [c.args[0] for c in sleep_mock.call_args_list] == [1, 2]


def test_client_closed_on_success_failure_and_cancellation(tmp_path, options, monkeypatch):
    monkeypatch.setattr(gemini, "CHUNK_SECONDS", 1)
    audio = audio_file(tmp_path / "audio.wav", 2)

    # Cancellation after chunk 1 keeps chunk 1 cached and closes client
    mock_client = Mock()
    good_resp = Mock(status_code=200)
    good_resp.json.return_value = steps_response("ok", word_info_from_text("ok", [("ok", 0.0, 0.5)]))
    mock_client.post.side_effect = [good_resp, KeyboardInterrupt()]
    monkeypatch.setattr(gemini, "_client", lambda: mock_client)

    with pytest.raises(KeyboardInterrupt):
        gemini.transcribe_gemini(audio, options)
    assert len(list((tmp_path / "gemini-chunks").rglob("*.json"))) == 1
    mock_client.close.assert_called_once()


@pytest.mark.parametrize("payload", [
    {},
    {"steps": "not-a-list"},
    {"status": "failed", "errors": [{"message": "secret-leak"}]},
    {"status": "cancelled"},
    {"status": "completed", "error": {"message": "secret-leak"}, "steps": []},
    steps_response("hi", [{"type": "word_info", "text": "hi", "start_offset": "-1s", "end_offset": "0.5s"}]),
    steps_response("hi", [{"type": "word_info", "text": "hi", "start_offset": "0.8s", "end_offset": "0.2s"}]),
    steps_response("hi", [{"type": "word_info", "text": "hi", "start_offset": "0s", "end_offset": "5.0s"}]),
])
def test_malformed_and_failed_responses_rejected_and_not_cached(
    tmp_path, options, monkeypatch, payload
):
    monkeypatch.setattr(
        gemini, "_client", lambda: make_mock_client(lambda req: httpx.Response(200, json=payload))
    )
    with pytest.raises(LectureUtilError) as caught:
        gemini.transcribe_gemini(audio_file(tmp_path / "audio.wav"), options)
    assert "secret-leak" not in str(caught.value)
    assert not list((tmp_path / "gemini-chunks").rglob("*.json"))


def test_empty_wrong_format_and_oversize_inputs(tmp_path, options, monkeypatch):
    mock_client = Mock()
    monkeypatch.setattr(gemini, "_client", lambda: mock_client)

    empty = audio_file(tmp_path / "empty.wav", 0)
    with pytest.raises(LectureUtilError, match="empty"):
        gemini.transcribe_gemini(empty, options)

    stereo = audio_file(tmp_path / "stereo.wav", 1, channels=2)
    with pytest.raises(LectureUtilError, match="16 kHz mono"):
        gemini.transcribe_gemini(stereo, options)

    valid = audio_file(tmp_path / "valid.wav", 1)
    monkeypatch.setattr(gemini, "MAX_INLINE_REQUEST_BYTES", 100)
    with pytest.raises(LectureUtilError, match="20 MB"):
        gemini.transcribe_gemini(valid, options)
    mock_client.post.assert_not_called()


def test_transcription_options_fingerprint_isolation_and_selected_model():
    local = TranscriptionOptions(
        model="large-v3",
        language="ko",
        device="cuda",
        compute_type="float16",
        batch_size=8,
        beam_size=5,
        transcription_provider="local",
        openai_transcription_model="whisper-1",
        gemini_transcription_model="gemini-transcribe-1",
    )
    assert local.selected_model == "large-v3"
    assert local.to_dict() == {
        "model": "large-v3",
        "language": "ko",
        "device": "cuda",
        "compute_type": "float16",
        "batch_size": 8,
        "beam_size": 5,
    }

    gem = TranscriptionOptions(
        model="other-local",
        language="ko",
        device="mlx",
        compute_type="int8",
        batch_size=16,
        beam_size=3,
        transcription_provider="gemini",
        gemini_transcription_model="gemini-transcribe-1",
    )
    assert gem.selected_model == "gemini-transcribe-1"
    assert gem.to_dict() == {
        "provider": "gemini",
        "model": "gemini-transcribe-1",
        "language": "ko",
        "chunk_version": 1,
    }


def test_gemini_configuration_validation_and_provider_overrides(tmp_path):
    assert "gemini" in TRANSCRIPTION_PROVIDERS
    assert GEMINI_TRANSCRIPTION_MODELS == ("gemini-transcribe-1",)

    vault = tmp_path / "vault"
    (vault / COURSES_DIRECTORY / "Course" / "Lectures").mkdir(parents=True)
    cfg = AppConfig(vault, tmp_path / "videos", "2026-08-31", transcription_provider="gemini")
    assert app_config_from_dict(cfg.to_dict()) == validate_app_config(cfg)

    # Legacy v2 config without gemini_transcription_model defaults cleanly
    legacy = cfg.to_dict()
    legacy.pop("gemini_transcription_model")
    assert app_config_from_dict(legacy).gemini_transcription_model == "gemini-transcribe-1"
    assert app_config_from_dict(cfg.to_dict(), video_only=True).transcription_provider == "local"

    # Invalid gemini model rejected with expected field
    with pytest.raises(TranscriptionOptionError, match="supported Gemini") as err:
        validate_app_config(replace(cfg, gemini_transcription_model="gemini-unknown"))
    assert err.value.field == "gemini-transcription-model"

    # Gemini ignores unvalidated local Whisper settings
    validate_app_config(replace(cfg, whisper_model="/missing/local-model", device="mlx", compute_type="int8"))

    # Invalid language rejected for gemini
    with pytest.raises(TranscriptionOptionError, match="Unsupported lecture language"):
        validate_transcription_options(TranscriptionOptions(transcription_provider="gemini", language="invalid"))

    # Provider overrides validation
    validate_provider_overrides("gemini", None, None, None, None, None, gemini_transcription_model="gemini-transcribe-1")
    with pytest.raises(LectureUtilError, match="only to local"):
        validate_provider_overrides("gemini", "turbo", None, None, None, None)
    with pytest.raises(LectureUtilError, match="--openai-transcription-model"):
        validate_provider_overrides("gemini", openai_transcription_model="whisper-1")
    with pytest.raises(LectureUtilError, match="--gemini-transcription-model"):
        validate_provider_overrides("local", gemini_transcription_model="gemini-transcribe-1")
    with pytest.raises(LectureUtilError, match="--gemini-transcription-model"):
        validate_provider_overrides("openai", gemini_transcription_model="gemini-transcribe-1")
    with pytest.raises(LectureUtilError, match="local, openai, or gemini"):
        validate_provider_overrides("other")
