"""Google AI Studio Gemini Transcribe 1 file transcription with recoverable chunks."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import shutil
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

from lecture_util.api_transcription import _boundary
from lecture_util.credentials import resolve_api_key
from lecture_util.errors import LectureUtilError
from lecture_util.models import Segment, Transcript, TranscriptionOptions
from lecture_util.progress import ProgressCallback, report
from lecture_util.state import atomic_write_json, file_digest

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com"
CHUNK_SECONDS = 300
MAX_INLINE_REQUEST_BYTES = 20_000_000

PAUSE_SPLIT_SECONDS = 0.8
MAX_CUE_DURATION_SECONDS = 6.0
MAX_CUE_CHARS = 80
SENTENCE_ENDINGS = frozenset(".?!。？！")
CLOSING_TRAILERS = "\"'”’)]}»」』"

BCP47_LANGUAGE_CODES: dict[str, str] = {
    "af": "af-ZA",
    "am": "am-ET",
    "ar": "ar-EG",
    "az": "az-AZ",
    "bg": "bg-BG",
    "bn": "bn-IN",
    "bs": "bs-BA",
    "ca": "ca-ES",
    "cs": "cs-CZ",
    "cy": "cy-GB",
    "da": "da-DK",
    "de": "de-DE",
    "el": "el-GR",
    "en": "en-US",
    "es": "es-ES",
    "et": "et-EE",
    "eu": "eu-ES",
    "fa": "fa-IR",
    "fi": "fi-FI",
    "fr": "fr-FR",
    "gl": "gl-ES",
    "gu": "gu-IN",
    "he": "he-IL",
    "hi": "hi-IN",
    "hr": "hr-HR",
    "hu": "hu-HU",
    "hy": "hy-AM",
    "id": "id-ID",
    "is": "is-IS",
    "it": "it-IT",
    "ja": "ja-JP",
    "ka": "ka-GE",
    "kk": "kk-KZ",
    "km": "km-KH",
    "kn": "kn-IN",
    "ko": "ko-KR",
    "lo": "lo-LA",
    "lt": "lt-LT",
    "lv": "lv-LV",
    "mk": "mk-MK",
    "ml": "ml-IN",
    "mn": "mn-MN",
    "mr": "mr-IN",
    "ms": "ms-MY",
    "my": "my-MM",
    "ne": "ne-NP",
    "nl": "nl-NL",
    "nn": "nb-NO",
    "no": "nb-NO",
    "pa": "pa-IN",
    "pl": "pl-PL",
    "pt": "pt-BR",
    "ro": "ro-RO",
    "ru": "ru-RU",
    "si": "si-LK",
    "sk": "sk-SK",
    "sl": "sl-SI",
    "sq": "sq-AL",
    "sr": "sr-RS",
    "sv": "sv-SE",
    "sw": "sw-KE",
    "ta": "ta-IN",
    "te": "te-IN",
    "th": "th-TH",
    "tl": "fil-PH",
    "tr": "tr-TR",
    "uk": "uk-UA",
    "ur": "ur-PK",
    "uz": "uz-UZ",
    "vi": "vi-VN",
    "yue": "yue-Hant-HK",
    "zh": "zh-CN",
}


@dataclass(frozen=True, slots=True)
class _TimedWord:
    start: float
    end: float
    text: str
    start_index: int | None
    end_index: int | None


def preflight_gemini() -> None:
    resolve_api_key("gemini")
    try:
        import httpx  # noqa: F401
    except ImportError:
        raise LectureUtilError("httpx is not installed. Run uv sync.") from None


def _client() -> httpx.Client:
    import httpx
    return httpx.Client(
        base_url=GEMINI_API_BASE_URL,
        headers={"x-goog-api-key": resolve_api_key("gemini")},
        timeout=httpx.Timeout(connect=30.0, read=180.0, write=60.0, pool=30.0),
    )


def _bcp47_language(language: str) -> str | None:
    normalized = language.strip()
    if not normalized or normalized == "auto":
        return None
    return BCP47_LANGUAGE_CODES.get(normalized.lower(), normalized)


def _build_request_payload(audio_bytes: bytes, options: TranscriptionOptions) -> dict[str, Any]:
    transcription_config: dict[str, Any] = {
        "mode": {
            "type": "verbatim",
            "timestamp_granularities": ["word"],
        }
    }
    bcp47 = _bcp47_language(options.language)
    if bcp47 is not None:
        transcription_config["language_codes"] = [bcp47]
    return {
        "model": options.gemini_transcription_model,
        "input": [
            {
                "type": "audio",
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": "audio/wav",
            }
        ],
        "store": False,
        "generation_config": {
            "transcription_config": transcription_config,
        },
    }


def _request(client: httpx.Client, path: Path, options: TranscriptionOptions) -> dict[str, Any]:
    import httpx

    payload = _build_request_payload(path.read_bytes(), options)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_INLINE_REQUEST_BYTES:
        raise LectureUtilError("Transcription request exceeds Gemini's 20 MB inline limit.")

    for attempt in range(3):
        try:
            response = client.post(
                "/v1beta/interactions",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise LectureUtilError(
                "Gemini connection failed or timed out. Check your connection and resume."
            ) from None
        except httpx.HTTPError:
            raise LectureUtilError("Gemini transcription request failed. Resume to retry.") from None

        status = response.status_code
        if status >= 400:
            retryable = status in {408, 409, 429} or status >= 500
            if retryable and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if status in {401, 403}:
                message = "Gemini authentication failed. Check the API key and permissions in lecture-util config."
            elif status == 429:
                message = "Gemini quota or rate limit reached. Check Google AI Studio billing/limits and resume later."
            elif status == 400:
                message = "Gemini rejected the transcription request (HTTP 400). Check the model and language settings."
            elif status == 404:
                message = "Gemini transcription model or endpoint was not found (HTTP 404). Check the configured model."
            else:
                message = f"Gemini transcription request failed (HTTP {status}). Resume to retry."
            # API error bodies can contain credentials or private request content.
            raise LectureUtilError(message) from None

        try:
            result = response.json()
        except ValueError:
            raise LectureUtilError(
                "Gemini returned an invalid transcription response. Resume to retry this chunk."
            ) from None
        if not isinstance(result, dict):
            raise LectureUtilError(
                "Gemini returned an invalid transcription response. Resume to retry this chunk."
            )
        return result
    raise AssertionError("unreachable")


def _parse_offset(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("bool offset")
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("s"):
            text = text[:-1].strip()
        seconds = float(text)
    else:
        raise ValueError("invalid offset")
    if not math.isfinite(seconds):
        raise ValueError("non-finite offset")
    return seconds


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip().rstrip(CLOSING_TRAILERS)
    return bool(stripped) and stripped[-1] in SENTENCE_ENDINGS


def _extract_text_blocks(data: dict[str, Any]) -> list[dict[str, Any]]:
    has_steps = "steps" in data
    has_outputs = "outputs" in data
    if not has_steps and not has_outputs:
        raise ValueError("missing steps and outputs")

    blocks: list[dict[str, Any]] = []
    if has_steps:
        steps = data["steps"]
        if not isinstance(steps, list):
            raise ValueError("invalid steps")
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("invalid step")
            if step.get("type") != "model_output":
                continue
            content = step.get("content")
            if content is None:
                continue
            if not isinstance(content, list):
                raise ValueError("invalid step content")
            for item in content:
                if not isinstance(item, dict):
                    raise ValueError("invalid content item")
                if item.get("type") == "text":
                    if not isinstance(item.get("text"), str):
                        raise ValueError("invalid text")
                    blocks.append(item)

    if not blocks and has_outputs:
        outputs = data["outputs"]
        if not isinstance(outputs, list):
            raise ValueError("invalid outputs")
        for item in outputs:
            if not isinstance(item, dict):
                raise ValueError("invalid output item")
            if item.get("type") == "text":
                if not isinstance(item.get("text"), str):
                    raise ValueError("invalid text")
                blocks.append(item)

    return blocks


def _parse_word_annotations(
    item: dict[str, Any], offset: float, duration: float
) -> list[_TimedWord]:
    annotations = item.get("annotations")
    if annotations is None:
        return []
    if not isinstance(annotations, list):
        raise ValueError("invalid annotations")
    words: list[_TimedWord] = []
    for ann in annotations:
        if not isinstance(ann, dict):
            raise ValueError("invalid annotation")
        if ann.get("type") != "word_info":
            continue
        start = _parse_offset(ann["start_offset"])
        end = _parse_offset(ann["end_offset"])
        if not 0.0 <= start <= end <= duration + 1.0:
            raise ValueError("invalid timestamps")
        abs_start = offset + min(start, duration)
        abs_end = offset + min(end, duration)
        raw_text = ann.get("text")
        if not isinstance(raw_text, str):
            raw_text = ann.get("word") if isinstance(ann.get("word"), str) else ""
        raw_start_idx = ann.get("start_index")
        raw_end_idx = ann.get("end_index")
        if (
            isinstance(raw_start_idx, int)
            and not isinstance(raw_start_idx, bool)
            and isinstance(raw_end_idx, int)
            and not isinstance(raw_end_idx, bool)
        ):
            start_idx: int | None = raw_start_idx
            end_idx: int | None = raw_end_idx
        else:
            start_idx = None
            end_idx = None
        words.append(_TimedWord(abs_start, abs_end, raw_text, start_idx, end_idx))
    return words


def _compute_byte_spans(
    text_bytes: bytes, words: list[_TimedWord]
) -> tuple[list[int], list[int]] | None:
    if not words:
        return None
    prev_end = 0
    for word in words:
        if word.start_index is None or word.end_index is None:
            return None
        if not (0 <= word.start_index <= word.end_index <= len(text_bytes)):
            return None
        if word.start_index < prev_end:
            return None
        prev_end = word.end_index

    n = len(words)
    starts = [0] * n
    ends = [0] * n
    try:
        first_start = words[0].start_index
        assert first_start is not None
        prefix = text_bytes[:first_start].decode("utf-8")
        lead_ws = len(prefix) - len(prefix.lstrip())
        starts[0] = len(prefix[:lead_ws].encode("utf-8"))

        for i in range(n):
            s_i = words[i].start_index
            e_i = words[i].end_index
            assert s_i is not None and e_i is not None
            text_bytes[s_i:e_i].decode("utf-8")
            if i + 1 < n:
                s_next = words[i + 1].start_index
                assert s_next is not None
                gap_str = text_bytes[e_i:s_next].decode("utf-8")
                ws = next((idx for idx, ch in enumerate(gap_str) if ch.isspace()), len(gap_str))
                ends[i] = e_i + len(gap_str[:ws].encode("utf-8"))
                rest = gap_str[ws:]
                skip = len(rest) - len(rest.lstrip())
                starts[i + 1] = e_i + len(gap_str[:ws + skip].encode("utf-8"))
            else:
                suffix = text_bytes[e_i:].decode("utf-8")
                ends[i] = e_i + len(suffix.rstrip().encode("utf-8"))
    except UnicodeDecodeError:
        return None
    return starts, ends


def _group_words_to_segments(content_text: str, words: list[_TimedWord]) -> list[Segment]:
    if not words:
        return []
    text_bytes = content_text.encode("utf-8")
    byte_spans = _compute_byte_spans(text_bytes, words)

    if byte_spans is not None:
        span_starts, span_ends = byte_spans

        def slice_text(first: int, last: int) -> str:
            return text_bytes[span_starts[first]:span_ends[last]].decode("utf-8").strip()
    else:
        def slice_text(first: int, last: int) -> str:
            return " ".join(
                word.text.strip() for word in words[first:last + 1] if word.text.strip()
            ).strip()

    segments: list[Segment] = []
    cue_first: int | None = None
    cue_last: int | None = None

    def flush() -> None:
        nonlocal cue_first, cue_last
        if cue_first is not None and cue_last is not None:
            text = slice_text(cue_first, cue_last)
            if text:
                segments.append(Segment(words[cue_first].start, words[cue_last].end, text))
        cue_first = None
        cue_last = None

    for idx, word in enumerate(words):
        if cue_first is not None:
            assert cue_last is not None
            if word.start - words[cue_last].end >= PAUSE_SPLIT_SECONDS:
                flush()
            else:
                candidate_duration = word.end - words[cue_first].start
                candidate_text = slice_text(cue_first, idx)
                if candidate_duration > MAX_CUE_DURATION_SECONDS or len(candidate_text) > MAX_CUE_CHARS:
                    flush()
        if cue_first is None:
            cue_first = idx
        cue_last = idx
        current_text = slice_text(cue_first, cue_last)
        current_duration = words[cue_last].end - words[cue_first].start
        if (
            _ends_sentence(current_text)
            or current_duration >= MAX_CUE_DURATION_SECONDS
            or len(current_text) >= MAX_CUE_CHARS
        ):
            flush()
    flush()
    return segments


def _result(
    data: dict[str, Any], options: TranscriptionOptions, offset: float, duration: float
) -> Transcript:
    if not isinstance(data, dict):
        raise LectureUtilError(
            "Gemini returned an invalid transcription response. Resume to retry this chunk."
        )
    status = data.get("status")
    if status in {"failed", "cancelled"}:
        raise LectureUtilError(f"Gemini transcription {status}. Resume to retry this chunk.")
    if data.get("error") or data.get("errors"):
        raise LectureUtilError(
            "Gemini transcription returned an error response. Resume to retry this chunk."
        )

    try:
        blocks = _extract_text_blocks(data)
        segments: list[Segment] = []
        has_untimed = False
        for block in blocks:
            text = block["text"]
            words = _parse_word_annotations(block, offset, duration)
            if words:
                grouped = _group_words_to_segments(text, words)
                if grouped:
                    segments.extend(grouped)
                elif text.strip():
                    has_untimed = True
                    segments.append(Segment(None, None, text.strip()))
            elif text.strip():
                has_untimed = True
                segments.append(Segment(None, None, text.strip()))
        timed = not has_untimed
        if not timed:
            segments = [Segment(None, None, segment.text) for segment in segments]
        detected_language = data.get("language")
        if detected_language is not None and not isinstance(detected_language, str):
            raise ValueError("invalid language")
        language = detected_language or (options.language if options.language != "auto" else "unknown")
    except (KeyError, ValueError, TypeError):
        raise LectureUtilError(
            "Gemini returned an invalid transcription response. Resume to retry this chunk."
        ) from None

    return Transcript(
        language,
        duration,
        "gemini",
        options.selected_model,
        options.selected_model,
        segments,
        requested_options=options.to_dict(),
        effective_options={**options.to_dict(), "timestamps": timed},
    )


def _read_chunk(
    path: Path,
    identity: dict[str, Any],
    options: TranscriptionOptions,
    offset: float,
    duration: float,
) -> Transcript | None:
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["identity"] != identity:
            return None
        response = record["response"]
        digest = hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest()
        if record["sha256"] != digest:
            raise ValueError("changed content")
        return _result(response, options, offset, duration)
    except (OSError, ValueError, KeyError, TypeError, LectureUtilError):
        raise LectureUtilError(
            f"Invalid Gemini chunk cache: {path}. Use --force to regenerate it."
        ) from None


def transcribe_gemini(
    audio: Path,
    options: TranscriptionOptions,
    *,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> Transcript:
    identity = {"audio_sha256": file_digest(audio), **options.to_dict()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = audio.parent / "gemini-chunks" / fingerprint
    segments: list[Segment] = []
    languages: list[str] = []
    has_untimed = False
    client = None
    try:
        if force and cache.exists():
            shutil.rmtree(cache)
        with wave.open(str(audio), "rb") as source, TemporaryDirectory(prefix="lecture-gemini-") as temporary:
            if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != 16000:
                raise LectureUtilError(
                    "Gemini transcription requires the extracted 16 kHz mono PCM WAV. Extract audio again."
                )
            rate, total = source.getframerate(), source.getnframes()
            if not total:
                raise LectureUtilError("Cannot transcribe an empty audio file.")
            cursor = index = 0
            while cursor < total:
                source.setpos(cursor)
                pcm = source.readframes(min(CHUNK_SECONDS * rate, total - cursor))
                frames = len(pcm) // 2
                if not frames:
                    raise LectureUtilError("The extracted WAV is truncated. Extract audio again.")
                if cursor + frames < total:
                    frames = _boundary(pcm, rate)
                offset, duration = cursor / rate, frames / rate
                chunk_identity = {**identity, "start_frame": cursor, "frames": frames}
                record_path = cache / f"{index:05d}.json"
                result = None if force else _read_chunk(record_path, chunk_identity, options, offset, duration)
                if result is None:
                    report(progress, "transcription", "update", f"Sending Gemini chunk {index + 1}", phase="upload")
                    chunk = Path(temporary) / "chunk.wav"
                    with wave.open(str(chunk), "wb") as target:
                        target.setparams(source.getparams())
                        target.writeframes(pcm[:2 * frames])
                    if client is None:
                        client = _client()
                    response = _request(client, chunk, options)
                    result = _result(response, options, offset, duration)
                    atomic_write_json(
                        record_path,
                        {
                            "identity": chunk_identity,
                            "response": response,
                            "sha256": hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest(),
                        },
                    )
                if result.segments and not result.has_timestamps:
                    has_untimed = True
                segments.extend(result.segments)
                languages.append(result.language)
                cursor += frames
                index += 1
                report(
                    progress,
                    "transcription",
                    "update",
                    f"Completed Gemini chunk {index}",
                    processed_seconds=cursor / rate,
                    total_seconds=total / rate,
                    phase="inference",
                )
    except (wave.Error, EOFError, OSError):
        raise LectureUtilError(
            "Could not read or prepare the Gemini audio chunks. Check the extracted WAV and cache directory."
        ) from None
    finally:
        if client is not None:
            client.close()

    timed = not has_untimed
    if not timed:
        segments = [Segment(None, None, segment.text) for segment in segments]
    language = max(dict.fromkeys(languages), key=languages.count)
    return Transcript(
        language,
        total / rate,
        "gemini",
        options.selected_model,
        options.selected_model,
        segments,
        requested_options=options.to_dict(),
        effective_options={**options.to_dict(), "timestamps": timed},
    )
