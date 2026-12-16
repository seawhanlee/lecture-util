from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
from dataclasses import dataclass

from lecture_util.errors import LectureUtilError


@dataclass(slots=True)
class Check:
    name: str
    ok: bool
    detail: str


def run_checks() -> list[Check]:
    checks: list[Check] = []
    for executable in ("yt-dlp", "ffmpeg", "ffprobe", "codex"):
        path = shutil.which(executable)
        checks.append(Check(executable, path is not None, path or "not found on PATH"))
    pdf_available = all(importlib.util.find_spec(name) is not None for name in ("pypdfium2", "PIL"))
    checks.append(Check("PDF reading", pdf_available,
                        "on-demand page rendering installed" if pdf_available else "run: uv sync"))

    from lecture_util.configuration import load_config
    try:
        config = load_config(validate_vault=False)
        if config is not None and config.transcription_provider == "openai":
            from lecture_util.api_transcription import preflight_openai
            preflight_openai()
            checks.append(Check("OpenAI transcription", True, f"{config.openai_transcription_model}; key available (no API request made)"))
            return checks
        if config is not None and config.transcription_provider == "gemini":
            from lecture_util.gemini_transcription import preflight_gemini
            try:
                preflight_gemini()
            except LectureUtilError as error:
                checks.append(Check("Gemini transcription", False, str(error)))
            else:
                checks.append(Check("Gemini transcription", True, f"{config.gemini_transcription_model}; key available (no API request made)"))
            return checks
    except LectureUtilError as error:
        checks.append(Check("Transcription configuration", False, str(error)))
        return checks

    system = platform.system()
    machine = platform.machine().lower()
    checks.append(Check("platform", True, f"{system} {machine}"))
    if system == "Darwin" and machine == "arm64":
        available = importlib.util.find_spec("mlx_whisper") is not None
        checks.append(Check("mlx-whisper", available, "installed" if available else "run: uv sync"))
    elif system == "Linux" and machine in {"x86_64", "amd64"}:
        available = importlib.util.find_spec("faster_whisper") is not None
        checks.append(Check("faster-whisper", available, "installed" if available else "run: uv sync"))
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            probe = subprocess.run(
                [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            checks.append(Check("NVIDIA GPU", probe.returncode == 0, probe.stdout.strip() or probe.stderr.strip()))
        else:
            checks.append(Check("NVIDIA GPU", False, "nvidia-smi not found; CPU requires --device cpu"))
    else:
        checks.append(Check("accelerator", False, "unsupported auto-detection platform"))
    return checks
