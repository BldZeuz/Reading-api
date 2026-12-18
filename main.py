from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool


# ============================================================
# OPTIONAL LOCAL .env LOADER (NEVER OVERWRITES SYSTEM ENV)
# ============================================================

def _load_local_dotenv() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return

    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except OSError:
        pass


_load_local_dotenv()


# ============================================================
# CONFIG
# ============================================================

APP_NAME = "Hybrid Reading Analysis API (Groq + Vosk Fallback)"
APP_VERSION = "3.2.0"

SAMPLE_RATE = 16_000

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_PATH = Path(os.getenv("VOSK_MODEL_PATH", "/opt/vosk-model"))

GROQ_API_URL = os.getenv(
    "GROQ_API_URL",
    "https://api.groq.com/openai/v1/audio/transcriptions",
).strip()

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "whisper-large-v3-turbo",
).strip()

GROQ_LANGUAGE = os.getenv(
    "GROQ_LANGUAGE",
    "en",
).strip()

GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "25"))
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0"))
GROQ_NO_SPEECH_THRESHOLD = float(os.getenv("GROQ_NO_SPEECH_THRESHOLD", "0.90"))

MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS", "60"))

# IMPORTANT:
# These should eventually be changed depending on:
# - Grade level
# - Quarter / school period
# - Passage difficulty
# Do NOT assume 110-180 WPM is appropriate for every Grade 1-3 learner.
TARGET_WPM_MIN = float(os.getenv("TARGET_WPM_MIN", "110"))
TARGET_WPM_MAX = float(os.getenv("TARGET_WPM_MAX", "180"))


# ============================================================
# READING PROFICIENCY WEIGHTS
# ============================================================

PROFICIENCY_WEIGHTS = {
    "accuracy": 0.30,
    "speed": 0.20,
    "prosody": 0.15,
    "comprehension": 0.35,
}


# ============================================================
# ENGINE CONFIG & SHARED CLIENTS / MODELS
# ============================================================

class GroqRateLimitError(RuntimeError):
    """Raised when Groq API responds with HTTP 429 Too Many Requests."""


_VOSK_MODEL: Any | None = None
_MODEL_LOCK = threading.Lock()

_HTTP_CLIENT: httpx.Client | None = None
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def _get_asr_engine_mode() -> str:
    mode = os.getenv("ASR_ENGINE", "hybrid").strip().lower()
    if mode in {"hybrid", "groq", "vosk"}:
        return mode
    return "hybrid"


def _should_preload_vosk() -> bool:
    raw = os.getenv("PRELOAD_MODEL", "auto").strip().lower()
    if raw in {"0", "false", "no"}:
        return False
    if raw in {"1", "true", "yes"}:
        return True
    # "auto": only preload Vosk if Groq won't be used as primary.
    # When GROQ_API_KEY is set in hybrid mode, load Vosk lazily on fallback
    # so Render Free stays well below 512 MB RAM during normal traffic.
    mode = _get_asr_engine_mode()
    if mode == "vosk":
        return True
    if mode == "hybrid" and not _get_groq_api_key():
        return True
    return False


def get_http_client() -> httpx.Client:
    global _HTTP_CLIENT

    if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
        return _HTTP_CLIENT

    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
            return _HTTP_CLIENT

        _HTTP_CLIENT = httpx.Client(
            timeout=httpx.Timeout(
                connect=8.0,
                read=GROQ_TIMEOUT_SECONDS,
                write=15.0,
                pool=8.0,
            ),
        )
        return _HTTP_CLIENT


def close_http_client() -> None:
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
            _HTTP_CLIENT.close()
        _HTTP_CLIENT = None


# ============================================================
# GENERAL HELPERS
# ============================================================

def clamp(
    value: float,
    low: float = 0.0,
    high: float = 100.0,
) -> float:
    return max(low, min(high, value))


def round_or_none(
    value: float | None,
    digits: int = 2,
) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


# ============================================================
# TEXT NORMALIZATION
# ============================================================

_ONES_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS_WORDS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


def _int_to_words(number: int) -> str:
    if number < 20:
        return _ONES_WORDS[number]
    if number < 100:
        tens, rem = divmod(number, 10)
        return _TENS_WORDS[tens] if rem == 0 else f"{_TENS_WORDS[tens]} {_ONES_WORDS[rem]}"
    hundreds, rem = divmod(number, 100)
    prefix = f"{_ONES_WORDS[hundreds]} hundred"
    return prefix if rem == 0 else f"{prefix} {_int_to_words(rem)}"


def normalize_text(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9']+", " ", text)

    tokens: list[str] = []
    for raw_token in text.split():
        token = raw_token.strip("'")
        if not token:
            continue
        # Whisper often transcribes spoken numbers as digits ("3") whereas
        # Vosk and reading passages write words ("three"). Normalize 0-999.
        if token.isdigit() and len(token) <= 3:
            tokens.extend(_int_to_words(int(token)).split())
        else:
            tokens.append(token)

    return " ".join(tokens)


# ============================================================
# WORD ALIGNMENT / ACCURACY
# ============================================================

def align_words(
    reference_text: str,
    spoken_text: str,
) -> dict[str, Any]:
    reference_words = normalize_text(reference_text).split()
    spoken_words = normalize_text(spoken_text).split()

    n = len(reference_words)
    m = len(spoken_words)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "deletion"

    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "insertion"

    priority = {
        "correct": 0,
        "substitution": 1,
        "deletion": 2,
        "insertion": 3,
    }

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            candidates: list[tuple[int, str]] = []
            if reference_words[i - 1] == spoken_words[j - 1]:
                candidates.append((dp[i - 1][j - 1], "correct"))
            else:
                candidates.append((dp[i - 1][j - 1] + 1, "substitution"))

            candidates.extend(
                [
                    (dp[i - 1][j] + 1, "deletion"),
                    (dp[i][j - 1] + 1, "insertion"),
                ]
            )

            cost, operation = min(
                candidates,
                key=lambda x: (x[0], priority[x[1]]),
            )
            dp[i][j] = cost
            back[i][j] = operation

    i = n
    j = m
    counts = {
        "correct": 0,
        "substitution": 0,
        "deletion": 0,
        "insertion": 0,
    }
    operations: list[dict[str, str | None]] = []

    while i > 0 or j > 0:
        operation = back[i][j]
        if operation in {"correct", "substitution"}:
            operations.append(
                {
                    "reference": reference_words[i - 1],
                    "spoken": spoken_words[j - 1],
                    "status": operation,
                }
            )
            counts[operation] += 1
            i -= 1
            j -= 1
        elif operation == "deletion":
            operations.append(
                {
                    "reference": reference_words[i - 1],
                    "spoken": None,
                    "status": operation,
                }
            )
            counts[operation] += 1
            i -= 1
        elif operation == "insertion":
            operations.append(
                {
                    "reference": None,
                    "spoken": spoken_words[j - 1],
                    "status": operation,
                }
            )
            counts[operation] += 1
            j -= 1
        else:
            break

    operations.reverse()

    errors = counts["substitution"] + counts["deletion"] + counts["insertion"]
    if n:
        wer = errors / n
        accuracy = clamp(100.0 * (1.0 - wer))
    else:
        wer = None
        accuracy = None

    return {
        "reference_word_count": n,
        "spoken_word_count": m,
        "correct": counts["correct"],
        "substitutions": counts["substitution"],
        "deletions": counts["deletion"],
        "insertions": counts["insertion"],
        "wer": round_or_none(wer, 4),
        "accuracy_score": round_or_none(accuracy),
        "word_feedback": operations,
    }


# ============================================================
# GENERIC RANGE SCORE & SPEED / FLUENCY
# ============================================================

def _range_score(
    value: float,
    ideal_low: float,
    ideal_high: float,
    outer_low: float,
    outer_high: float,
) -> float:
    if ideal_low <= value <= ideal_high:
        return 100.0

    if value < ideal_low:
        if value <= outer_low:
            return 0.0
        return 100.0 * (value - outer_low) / max(ideal_low - outer_low, 1e-9)

    if value >= outer_high:
        return 0.0

    return 100.0 * (outer_high - value) / max(outer_high - ideal_high, 1e-9)


def calculate_speed(
    recognized_word_count: int,
    correct_word_count: int,
    total_seconds: float,
    active_speech_seconds: float,
) -> dict[str, Any]:
    gross_wpm = recognized_word_count * 60.0 / total_seconds if total_seconds > 0 else 0.0
    wcpm = correct_word_count * 60.0 / total_seconds if total_seconds > 0 else 0.0
    articulation_wpm = (
        recognized_word_count * 60.0 / active_speech_seconds
        if active_speech_seconds > 0
        else 0.0
    )

    score = _range_score(
        wcpm,
        TARGET_WPM_MIN,
        TARGET_WPM_MAX,
        0.0,
        max(TARGET_WPM_MAX * 1.6, TARGET_WPM_MAX + 60),
    )

    if wcpm < TARGET_WPM_MIN:
        label = "slow"
    elif wcpm > TARGET_WPM_MAX:
        label = "fast"
    else:
        label = "good"

    return {
        "recognized_word_count": int(recognized_word_count),
        "correct_word_count": int(correct_word_count),
        "gross_wpm": round_or_none(gross_wpm),
        "wcpm": round_or_none(wcpm),
        "articulation_wpm": round_or_none(articulation_wpm),
        "speed_score": round_or_none(score),
        "pace_label": label,
        "target_wpm_range": [TARGET_WPM_MIN, TARGET_WPM_MAX],
        "note": (
            "speed_score is based on WCPM (correct words per minute). "
            "Use grade-appropriate TARGET_WPM_MIN/TARGET_WPM_MAX values."
        ),
    }


# ============================================================
# READING PROFICIENCY
# ============================================================

def calculate_reading_proficiency(
    accuracy: float | None,
    speed: float | None,
    prosody: float | None,
    comprehension: float | None,
) -> dict[str, Any]:
    """
    Application-level reading proficiency.

    Weights:
        Accuracy       = 30%
        Speed          = 20%
        Prosody        = 15%
        Comprehension  = 35%
    """
    raw_components = {
        "accuracy": accuracy,
        "speed": speed,
        "prosody": prosody,
        "comprehension": comprehension,
    }

    missing_oral = [
        name for name in ("accuracy", "speed", "prosody") if raw_components[name] is None
    ]

    if missing_oral:
        return {
            "overall_score": None,
            "base_weighted_score": None,
            "status": "incomplete",
            "level": "Incomplete",
            "weakest_skill": None,
            "recommended_activity": None,
            "components": {key: round_or_none(value) for key, value in raw_components.items()},
            "weights": PROFICIENCY_WEIGHTS,
            "gates_applied": [],
            "message": "Missing required oral-reading score(s): " + ", ".join(missing_oral),
        }

    if comprehension is None:
        oral_values = {
            "accuracy": clamp(float(accuracy)),
            "speed": clamp(float(speed)),
            "prosody": clamp(float(prosody)),
        }
        weakest_oral = min(oral_values, key=lambda name: oral_values[name])

        return {
            "overall_score": None,
            "base_weighted_score": None,
            "status": "waiting_for_comprehension",
            "level": "Waiting for comprehension",
            "weakest_skill": weakest_oral,
            "recommended_activity": None,
            "components": {
                "accuracy": round(oral_values["accuracy"], 1),
                "speed": round(oral_values["speed"], 1),
                "prosody": round(oral_values["prosody"], 1),
                "comprehension": None,
            },
            "weights": PROFICIENCY_WEIGHTS,
            "gates_applied": [],
            "message": (
                "Complete the comprehension activity to calculate overall reading proficiency."
            ),
        }

    components = {
        "accuracy": clamp(float(accuracy)),
        "speed": clamp(float(speed)),
        "prosody": clamp(float(prosody)),
        "comprehension": clamp(float(comprehension)),
    }

    base_score = sum(components[name] * PROFICIENCY_WEIGHTS[name] for name in PROFICIENCY_WEIGHTS)
    overall_score = base_score
    gates_applied: list[str] = []

    if components["accuracy"] < 60:
        overall_score = min(overall_score, 59.0)
        gates_applied.append("accuracy_below_60")

    if components["comprehension"] < 60:
        overall_score = min(overall_score, 69.0)
        gates_applied.append("comprehension_below_60")

    if overall_score >= 90:
        level = "Strong"
    elif overall_score >= 80:
        level = "On Track"
    elif overall_score >= 70:
        level = "Developing"
    elif overall_score >= 60:
        level = "Needs Practice"
    else:
        level = "Needs Support"

    weakest_skill = min(components, key=lambda name: components[name])

    recommendations = {
        "accuracy": "phonics_and_word_decoding",
        "speed": "repeated_reading_and_fluency",
        "prosody": "expression_and_phrase_reading",
        "comprehension": "reading_comprehension",
    }

    return {
        "overall_score": round(overall_score, 1),
        "base_weighted_score": round(base_score, 1),
        "status": "complete",
        "level": level,
        "weakest_skill": weakest_skill,
        "recommended_activity": recommendations[weakest_skill],
        "components": {name: round(value, 1) for name, value in components.items()},
        "weights": PROFICIENCY_WEIGHTS,
        "gates_applied": gates_applied,
        "message": (
            "Application-level proficiency estimate. "
            "Calibrate weights and thresholds to your curriculum before "
            "using this as an official educational classification."
        ),
    }


# ============================================================
# FFMPEG & WAV READER
# ============================================================

def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found. Use the included Dockerfile or install FFmpeg."
        )


def convert_to_wav(
    input_path: str | Path,
    output_path: str | Path,
) -> None:
    ensure_ffmpeg()

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=45,
    )

    if result.returncode != 0:
        message = (result.stderr or "FFmpeg could not decode the uploaded audio.").strip()
        raise ValueError(message[-1200:])


def load_pcm16_wav(
    wav_path: str | Path,
) -> tuple[np.ndarray, bytes, float]:
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
            raise ValueError("Normalized WAV must be mono 16-bit PCM.")

        if wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {wf.getframerate()} Hz.")

        frames = wf.readframes(wf.getnframes())

    samples_i16 = np.frombuffer(frames, dtype="<i2")
    audio = samples_i16.astype(np.float32) / 32768.0
    duration = len(audio) / float(SAMPLE_RATE)

    if duration <= 0.05:
        raise ValueError("Audio is too short to analyze.")

    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(
            f"Audio is {duration:.1f}s; maximum allowed is {MAX_AUDIO_SECONDS:.0f}s."
        )

    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-5:
        raise ValueError("Audio is silent or nearly silent.")

    return audio, frames, duration


# ============================================================
# LIGHTWEIGHT PROSODY
# ============================================================

def _frame_rms(
    audio: np.ndarray,
    frame_length: int = 320,
    hop_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    if len(audio) < frame_length:
        padded = np.pad(audio, (0, frame_length - len(audio)))
        return (
            np.array([float(np.sqrt(np.mean(padded * padded) + 1e-12))], dtype=np.float32),
            np.array([0], dtype=np.int64),
        )

    starts = np.arange(0, len(audio) - frame_length + 1, hop_length, dtype=np.int64)
    rms = np.empty(len(starts), dtype=np.float32)

    for idx, start in enumerate(starts):
        frame = audio[start : start + frame_length]
        rms[idx] = float(np.sqrt(np.mean(frame * frame) + 1e-12))

    return rms, starts


def _estimate_pitch_hz(
    frame: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> float | None:
    x = np.asarray(frame[::2], dtype=np.float32)
    ds_sr = sr // 2

    if len(x) < 160:
        return None

    x = x - float(np.mean(x))
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return None

    x *= np.hanning(len(x)).astype(np.float32)

    corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    if corr.size == 0 or corr[0] <= 1e-9:
        return None

    min_hz = 65.0
    max_hz = 400.0
    min_lag = max(1, int(ds_sr / max_hz))
    max_lag = min(len(corr) - 1, int(ds_sr / min_hz))

    if max_lag <= min_lag:
        return None

    segment = corr[min_lag : max_lag + 1]
    lag = min_lag + int(np.argmax(segment))
    confidence = float(corr[lag] / max(corr[0], 1e-9))

    if confidence < 0.28:
        return None

    return float(ds_sr / lag)


def calculate_acoustics(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> dict[str, Any]:
    total_seconds = len(audio) / float(sr)
    rms, starts = _frame_rms(audio)
    max_rms = float(np.max(rms)) if rms.size else 0.0

    if max_rms <= 1e-7:
        raise ValueError("Audio is silent or nearly silent.")

    threshold = max(max_rms * 0.063, 0.002)
    speech_mask = rms >= threshold

    if not np.any(speech_mask):
        raise ValueError("No speech-like audio was detected.")

    hop_seconds = 160.0 / sr
    first_speech = int(np.argmax(speech_mask))
    last_speech = len(speech_mask) - 1 - int(np.argmax(speech_mask[::-1]))
    active_speech_seconds = float(np.sum(speech_mask) * hop_seconds)

    pause_count = 0
    pause_seconds = 0.0
    min_pause_frames = max(1, int(round(0.15 / hop_seconds)))
    run = 0

    for flag in speech_mask[first_speech : last_speech + 1]:
        if not flag:
            run += 1
        else:
            if run >= min_pause_frames:
                pause_count += 1
                pause_seconds += run * hop_seconds
            run = 0

    if run >= min_pause_frames:
        pause_count += 1
        pause_seconds += run * hop_seconds

    pause_ratio = pause_seconds / total_seconds if total_seconds > 0 else 0.0

    voiced_rms = rms[speech_mask]
    energy_mean = float(np.mean(voiced_rms)) if voiced_rms.size else 0.0
    energy_cv = float(np.std(voiced_rms) / energy_mean) if energy_mean > 1e-9 else 0.0

    pitch_frame_length = int(0.04 * sr)
    candidate_starts = starts[speech_mask]
    candidate_starts = candidate_starts[candidate_starts + pitch_frame_length <= len(audio)]

    if len(candidate_starts) > 120:
        indices = np.linspace(0, len(candidate_starts) - 1, 120, dtype=np.int64)
        candidate_starts = candidate_starts[indices]

    pitches: list[float] = []
    for start in candidate_starts:
        pitch = _estimate_pitch_hz(audio[int(start) : int(start) + pitch_frame_length], sr)
        if pitch is not None and math.isfinite(pitch):
            pitches.append(pitch)

    if pitches:
        pitch_values = np.asarray(pitches, dtype=np.float32)
        pitch_mean = float(np.mean(pitch_values))
        pitch_std = float(np.std(pitch_values))
        pitch_cv = pitch_std / max(pitch_mean, 1e-9)
        pitch_range = float(
            np.percentile(pitch_values, 90) - np.percentile(pitch_values, 10)
        )
        voiced_ratio = len(pitches) / max(len(candidate_starts), 1)
    else:
        pitch_mean = 0.0
        pitch_std = 0.0
        pitch_cv = 0.0
        pitch_range = 0.0
        voiced_ratio = 0.0

    pitch_score = _range_score(pitch_cv, 0.05, 0.30, 0.0, 0.60)
    energy_score = _range_score(energy_cv, 0.10, 0.55, 0.0, 1.10)
    pause_score = _range_score(pause_ratio, 0.0, 0.22, 0.0, 0.55)
    prosody_score = 0.45 * pitch_score + 0.30 * energy_score + 0.25 * pause_score

    return {
        "duration_seconds": round_or_none(total_seconds),
        "active_speech_seconds": round_or_none(active_speech_seconds),
        "internal_pause_seconds": round_or_none(pause_seconds),
        "pause_count": pause_count,
        "pause_ratio": round_or_none(pause_ratio, 4),
        "pitch_mean_hz": round_or_none(pitch_mean),
        "pitch_std_hz": round_or_none(pitch_std),
        "pitch_range_hz_p10_p90": round_or_none(pitch_range),
        "pitch_variation_cv": round_or_none(pitch_cv, 4),
        "voiced_ratio": round_or_none(voiced_ratio, 4),
        "energy_variation_cv": round_or_none(energy_cv, 4),
        "prosody_score": round_or_none(clamp(prosody_score)),
        "prosody_components": {
            "pitch_variation_score": round_or_none(pitch_score),
            "energy_variation_score": round_or_none(energy_score),
            "pause_score": round_or_none(pause_score),
        },
    }


# ============================================================
# VOSK MODEL & TRANSCRIPTION (OFFLINE FALLBACK)
# ============================================================

def get_vosk_model() -> Any:
    global _VOSK_MODEL

    if _VOSK_MODEL is not None:
        return _VOSK_MODEL

    with _MODEL_LOCK:
        if _VOSK_MODEL is not None:
            return _VOSK_MODEL

        try:
            from vosk import Model, SetLogLevel
        except ImportError as exc:
            raise RuntimeError(
                "Vosk is not installed. Install requirements.txt or use the Dockerfile."
            ) from exc

        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Vosk model not found at {MODEL_PATH}. "
                "The Dockerfile should download it automatically."
            )

        SetLogLevel(-1)
        started = time.perf_counter()
        _VOSK_MODEL = Model(str(MODEL_PATH))
        elapsed = time.perf_counter() - started
        print(
            f"[VOSK] Model loaded in {elapsed:.2f}s from {MODEL_PATH}",
            flush=True,
        )
        return _VOSK_MODEL


def _build_reference_grammar(reference_text: str) -> str | None:
    words = normalize_text(reference_text).split()
    if not words:
        return None
    unique_words = list(dict.fromkeys(words))
    unique_words.append("[unk]")
    return json.dumps(unique_words)


def transcribe_vosk(
    pcm_bytes: bytes,
    reference_text: str | None = None,
    constrain_vocabulary: bool = False,
) -> dict[str, Any]:
    try:
        from vosk import KaldiRecognizer
    except ImportError as exc:
        raise RuntimeError("Vosk is not installed.") from exc

    model = get_vosk_model()
    grammar = (
        _build_reference_grammar(reference_text or "")
        if constrain_vocabulary
        else None
    )

    if grammar:
        recognizer = KaldiRecognizer(model, SAMPLE_RATE, grammar)
    else:
        recognizer = KaldiRecognizer(model, SAMPLE_RATE)

    recognizer.SetWords(True)

    all_words: list[dict[str, Any]] = []
    text_parts: list[str] = []
    chunk_bytes = 8000  # 0.25s of PCM16 @ 16 kHz

    for offset in range(0, len(pcm_bytes), chunk_bytes):
        chunk = pcm_bytes[offset : offset + chunk_bytes]
        if recognizer.AcceptWaveform(chunk):
            payload = json.loads(recognizer.Result() or "{}")
            if payload.get("text"):
                text_parts.append(str(payload["text"]))
            if isinstance(payload.get("result"), list):
                all_words.extend(payload["result"])

    payload = json.loads(recognizer.FinalResult() or "{}")
    if payload.get("text"):
        text_parts.append(str(payload["text"]))
    if isinstance(payload.get("result"), list):
        all_words.extend(payload["result"])

    normalized_words = [
        {
            "word": str(item.get("word", "")).strip(),
            "start": round_or_none(item.get("start")),
            "end": round_or_none(item.get("end")),
            "confidence": round_or_none(item.get("conf"), 4),
        }
        for item in all_words
    ]

    transcript = " ".join(part.strip() for part in text_parts if part.strip()).strip()
    if not transcript and normalized_words:
        transcript = " ".join(item["word"] for item in normalized_words if item["word"])

    return {
        "engine": "vosk",
        "model": VOSK_MODEL_NAME,
        "text": transcript,
        "words": normalized_words,
        "constrained_vocabulary": bool(grammar),
    }


# ============================================================
# GROQ WHISPER TRANSCRIPTION (PRIMARY)
# ============================================================

def _build_reference_prompt(reference_text: str, max_chars: int = 500) -> str | None:
    words = normalize_text(reference_text).split()
    if not words:
        return None

    unique_words = list(dict.fromkeys(words))
    selected: list[str] = []
    total_chars = 0

    for word in unique_words:
        addition = len(word) + (2 if selected else 0)
        if total_chars + addition > max_chars:
            break
        selected.append(word)
        total_chars += addition

    return ", ".join(selected) if selected else None


def _is_hallucinated_segment(segment: dict[str, Any]) -> bool:
    try:
        no_speech_prob = float(segment.get("no_speech_prob", 0.0))
    except (TypeError, ValueError):
        no_speech_prob = 0.0

    try:
        avg_logprob = float(segment.get("avg_logprob", 0.0))
    except (TypeError, ValueError):
        avg_logprob = 0.0

    try:
        compression_ratio = float(segment.get("compression_ratio", 0.0))
    except (TypeError, ValueError):
        compression_ratio = 0.0

    if no_speech_prob >= GROQ_NO_SPEECH_THRESHOLD and avg_logprob <= -1.0:
        return True

    if no_speech_prob >= 0.85 and compression_ratio >= 2.4:
        return True

    return False


def _segment_confidence(segment: dict[str, Any]) -> float | None:
    raw_logprob = segment.get("avg_logprob")
    if raw_logprob is None:
        return None
    try:
        logprob = float(raw_logprob)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(logprob):
        return None
    return clamp(math.exp(logprob), 0.0, 1.0)


def _extract_groq_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"]).strip()
            if isinstance(error, str) and error.strip():
                return error.strip()
            if data.get("message"):
                return str(data["message"]).strip()
    except ValueError:
        pass
    return (response.text or f"HTTP {response.status_code}").strip()[:500]


def _parse_groq_verbose_response(
    payload: dict[str, Any],
    constrained_vocabulary: bool,
) -> dict[str, Any]:
    raw_segments = [
        seg for seg in (payload.get("segments") or []) if isinstance(seg, dict)
    ]
    raw_words = [
        item for item in (payload.get("words") or []) if isinstance(item, dict)
    ]

    kept_segments: list[dict[str, Any]] = []
    hallucinated_spans: list[tuple[float, float]] = []

    for seg in raw_segments:
        if _is_hallucinated_segment(seg):
            try:
                seg_start = float(seg.get("start", 0.0))
                seg_end = float(seg.get("end", 0.0))
                hallucinated_spans.append((seg_start, seg_end))
            except (TypeError, ValueError):
                pass
        else:
            kept_segments.append(seg)

    def _find_segment_confidence(start: float | None, end: float | None) -> float | None:
        if not kept_segments or start is None:
            return None
        mid = (start + end) / 2.0 if end is not None else start
        best_seg: dict[str, Any] | None = None
        best_dist = float("inf")
        for seg in kept_segments:
            try:
                s0 = float(seg.get("start", 0.0))
                s1 = float(seg.get("end", 0.0))
            except (TypeError, ValueError):
                continue
            if s0 - 0.05 <= mid <= s1 + 0.05:
                return _segment_confidence(seg)
            dist = min(abs(mid - s0), abs(mid - s1))
            if dist < best_dist:
                best_dist = dist
                best_seg = seg
        if best_seg is not None and best_dist <= 0.35:
            return _segment_confidence(best_seg)
        return None

    normalized_words: list[dict[str, Any]] = []

    for item in raw_words:
        word_text = str(item.get("word", "")).strip()
        if not word_text:
            continue

        raw_start = item.get("start")
        raw_end = item.get("end")
        try:
            start_f = float(raw_start) if raw_start is not None else None
        except (TypeError, ValueError):
            start_f = None
        try:
            end_f = float(raw_end) if raw_end is not None else None
        except (TypeError, ValueError):
            end_f = None

        if hallucinated_spans and start_f is not None:
            mid = (start_f + end_f) / 2.0 if end_f is not None else start_f
            if any(h0 <= mid <= h1 for h0, h1 in hallucinated_spans):
                continue

        conf = _find_segment_confidence(start_f, end_f)
        normalized_words.append(
            {
                "word": word_text,
                "start": round_or_none(start_f),
                "end": round_or_none(end_f),
                "confidence": round_or_none(conf, 4),
            }
        )

    if hallucinated_spans:
        transcript = " ".join(
            str(seg.get("text", "")).strip()
            for seg in kept_segments
            if str(seg.get("text", "")).strip()
        ).strip()
        if not transcript and normalized_words:
            transcript = " ".join(item["word"] for item in normalized_words).strip()
    else:
        transcript = str(payload.get("text", "")).strip()
        if not transcript and normalized_words:
            transcript = " ".join(item["word"] for item in normalized_words).strip()

    return {
        "engine": "groq",
        "model": GROQ_MODEL,
        "text": transcript,
        "words": normalized_words,
        "constrained_vocabulary": constrained_vocabulary,
        "filtered_hallucinated_segments": len(hallucinated_spans),
    }


def transcribe_groq(
    wav_path: str | Path,
    reference_text: str | None = None,
    constrain_vocabulary: bool = False,
) -> dict[str, Any]:
    api_key = _get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    wav_bytes = Path(wav_path).read_bytes()

    prompt_text = (
        _build_reference_prompt(reference_text or "")
        if constrain_vocabulary
        else None
    )

    form_data: dict[str, Any] = {
        "model": GROQ_MODEL,
        "response_format": "verbose_json",
        "temperature": str(GROQ_TEMPERATURE),
        "timestamp_granularities[]": ["word", "segment"],
    }
    if GROQ_LANGUAGE:
        form_data["language"] = GROQ_LANGUAGE
    if prompt_text:
        form_data["prompt"] = prompt_text

    headers = {"Authorization": f"Bearer {api_key}"}
    client = get_http_client()

    response: httpx.Response | None = None

    # Retry once only on fast upstream 502/503/504; fail over quickly on timeouts
    for attempt in range(2):
        try:
            response = client.post(
                GROQ_API_URL,
                headers=headers,
                data=form_data,
                files={"file": ("normalized.wav", wav_bytes, "audio/wav")},
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise RuntimeError(
                f"Groq network error: {type(exc).__name__}: {exc}"
            ) from exc

        if response.status_code in {502, 503, 504} and attempt == 0:
            time.sleep(0.4)
            continue
        break

    if response is None:
        raise RuntimeError("Groq returned no HTTP response.")

    if response.status_code in {401, 403}:
        raise RuntimeError("Groq API authentication failed (check GROQ_API_KEY).")

    if response.status_code == 429:
        retry_after = response.headers.get("retry-after")
        detail = _extract_groq_error_message(response)
        suffix = f" Retry after {retry_after}s." if retry_after else ""
        raise GroqRateLimitError(
            f"Groq API rate limit reached: {detail}.{suffix}".replace("..", ".")
        )

    if response.status_code in {400, 413, 422}:
        detail = _extract_groq_error_message(response)
        raise ValueError(f"Groq rejected the audio request: {detail}")

    if response.status_code >= 400:
        detail = _extract_groq_error_message(response)
        raise RuntimeError(f"Groq API error (HTTP {response.status_code}): {detail}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Groq API returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("Groq API returned an unexpected payload type.")

    return _parse_groq_verbose_response(
        payload,
        constrained_vocabulary=bool(prompt_text),
    )


# ============================================================
# HYBRID TRANSCRIPTION ROUTER (GROQ PRIMARY -> VOSK FALLBACK)
# ============================================================

def transcribe_audio(
    wav_path: str | Path,
    pcm_bytes: bytes,
    reference_text: str | None = None,
    constrain_vocabulary: bool = False,
) -> dict[str, Any]:
    mode = _get_asr_engine_mode()

    if mode == "vosk":
        vosk_res = transcribe_vosk(pcm_bytes, reference_text, constrain_vocabulary)
        vosk_res["fallback_used"] = False
        vosk_res["fallback_reason"] = None
        return vosk_res

    if mode == "groq":
        groq_res = transcribe_groq(wav_path, reference_text, constrain_vocabulary)
        groq_res["fallback_used"] = False
        groq_res["fallback_reason"] = None
        return groq_res

    # Hybrid mode: Groq primary -> Vosk automatic fallback
    if not _get_groq_api_key():
        reason = "GROQ_API_KEY is not configured."
        print(f"[ASR] {reason} Using Vosk fallback.", flush=True)
        vosk_res = transcribe_vosk(pcm_bytes, reference_text, constrain_vocabulary)
        vosk_res["fallback_used"] = True
        vosk_res["fallback_reason"] = reason
        return vosk_res

    try:
        groq_res = transcribe_groq(wav_path, reference_text, constrain_vocabulary)
    except Exception as groq_exc:
        reason = str(groq_exc) or type(groq_exc).__name__
        print(f"[ASR] Groq failed ({reason}); falling back to Vosk.", flush=True)
        try:
            vosk_res = transcribe_vosk(pcm_bytes, reference_text, constrain_vocabulary)
            vosk_res["fallback_used"] = True
            vosk_res["fallback_reason"] = reason
            return vosk_res
        except Exception as vosk_exc:
            if isinstance(groq_exc, GroqRateLimitError):
                raise GroqRateLimitError(
                    f"{groq_exc} (Vosk fallback unavailable: {vosk_exc})"
                ) from vosk_exc
            raise RuntimeError(
                f"Groq transcription failed ({reason}) and Vosk fallback also failed ({vosk_exc})."
            ) from vosk_exc

    # Safety net: if Groq returned empty text on speech-like audio, try Vosk
    if not groq_res["text"].strip():
        try:
            vosk_res = transcribe_vosk(pcm_bytes, reference_text, constrain_vocabulary)
            if vosk_res["text"].strip():
                print(
                    "[ASR] Groq returned empty transcript on speech-like audio; using Vosk fallback.",
                    flush=True,
                )
                vosk_res["fallback_used"] = True
                vosk_res["fallback_reason"] = "Groq returned empty transcript on speech-like audio."
                return vosk_res
        except Exception as vosk_exc:
            print(f"[ASR] Optional empty-transcript Vosk check skipped: {vosk_exc}", flush=True)

    groq_res["fallback_used"] = False
    groq_res["fallback_reason"] = None
    return groq_res


# ============================================================
# COMPLETE AUDIO ANALYSIS
# ============================================================

def analyze_wav(
    wav_path: str | Path,
    reference_text: str | None = None,
    constrain_vocabulary: bool = False,
) -> dict[str, Any]:
    total_start = time.perf_counter()

    load_start = time.perf_counter()
    audio, pcm_bytes, duration = load_pcm16_wav(wav_path)
    load_ms = (time.perf_counter() - load_start) * 1000

    prosody_start = time.perf_counter()
    acoustics = calculate_acoustics(audio, SAMPLE_RATE)
    prosody_ms = (time.perf_counter() - prosody_start) * 1000

    asr_start = time.perf_counter()
    transcript = transcribe_audio(
        wav_path=wav_path,
        pcm_bytes=pcm_bytes,
        reference_text=reference_text,
        constrain_vocabulary=constrain_vocabulary,
    )
    asr_ms = (time.perf_counter() - asr_start) * 1000

    engine_used = transcript["engine"]
    model_used = transcript["model"]
    spoken_text = transcript["text"]
    recognized_word_count = len(normalize_text(spoken_text).split())

    accuracy = None
    if reference_text and normalize_text(reference_text):
        accuracy = align_words(reference_text, spoken_text)

    if accuracy is not None:
        correct_word_count = int(accuracy["correct"])
    else:
        correct_word_count = recognized_word_count

    speed = calculate_speed(
        recognized_word_count=recognized_word_count,
        correct_word_count=correct_word_count,
        total_seconds=float(acoustics["duration_seconds"] or duration),
        active_speech_seconds=float(acoustics["active_speech_seconds"] or duration),
    )

    total_ms = (time.perf_counter() - total_start) * 1000

    print(
        f"[TIMING] engine={engine_used} fallback={transcript['fallback_used']} "
        f"audio={duration:.2f}s load={load_ms:.0f}ms prosody={prosody_ms:.0f}ms "
        f"asr={asr_ms:.0f}ms total={total_ms:.0f}ms",
        flush=True,
    )

    return {
        "model": model_used,
        "engine": engine_used,
        "transcript": spoken_text,
        "word_timestamps": transcript["words"],
        "accuracy": accuracy,
        "speed": speed,
        "prosody": acoustics,
        "timing": {
            "audio_duration_seconds": round(duration, 2),
            "audio_load_ms": round(load_ms),
            "prosody_ms": round(prosody_ms),
            "asr_ms": round(asr_ms),
            "total_analysis_ms": round(total_ms),
        },
        "notes": {
            "accuracy": (
                f"Word-level reading accuracy based on {engine_used} ({model_used}) "
                "transcription vs reference_text; not phoneme-level pronunciation scoring."
            ),
            "speed": (
                "speed_score uses correct words per minute (WCPM). "
                "Use grade-appropriate WPM targets."
            ),
            "prosody": (
                "Lightweight heuristic from pitch variation, energy variation and pauses."
            ),
            "constrained_vocabulary": transcript["constrained_vocabulary"],
            "fallback_used": transcript["fallback_used"],
            "fallback_reason": transcript["fallback_reason"],
        },
    }


# ============================================================
# FASTAPI LIFESPAN & APP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    get_http_client()
    if _should_preload_vosk():
        raw_preload = os.getenv("PRELOAD_MODEL", "auto").strip().lower()
        if raw_preload in {"1", "true", "yes"} or MODEL_PATH.exists():
            await run_in_threadpool(get_vosk_model)
        else:
            print(
                f"[STARTUP] Vosk model not found at {MODEL_PATH}; skipping auto-preload.",
                flush=True,
            )
    else:
        print(
            "[STARTUP] Hybrid mode active (Groq primary). "
            "Vosk fallback will load lazily only if needed.",
            flush=True,
        )

    try:
        yield
    finally:
        close_http_client()


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

allow_origins = [
    x.strip()
    for x in os.getenv("ALLOW_ORIGINS", "*").split(",")
    if x.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False if allow_origins == ["*"] else True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# FILE UPLOAD
# ============================================================

async def save_upload_limited(
    upload: UploadFile,
    destination: Path,
) -> int:
    max_bytes = int(MAX_UPLOAD_MB * 1024 * 1024)
    written = 0

    with destination.open("wb") as output_file:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_UPLOAD_MB:g} MB limit.",
                )
            output_file.write(chunk)

    if written == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return written


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root() -> dict[str, Any]:
    mode = _get_asr_engine_mode()
    return {
        "name": APP_NAME,
        "status": "ok",
        "version": APP_VERSION,
        "engine": mode,
        "model": VOSK_MODEL_NAME if mode == "vosk" else GROQ_MODEL,
        "fallback_engine": "vosk" if mode == "hybrid" else None,
        "fallback_model": VOSK_MODEL_NAME if mode == "hybrid" else None,
        "endpoints": {
            "analyze": "POST /analyze",
            "calculate_proficiency": "POST /calculate-proficiency",
            "health": "GET /health",
        },
        "proficiency_weights": PROFICIENCY_WEIGHTS,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine_mode": _get_asr_engine_mode(),
        "groq_model": GROQ_MODEL,
        "groq_api_key_configured": bool(_get_groq_api_key()),
        "vosk_model": VOSK_MODEL_NAME,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "model_path_exists": MODEL_PATH.exists(),
        "model_loaded": _VOSK_MODEL is not None,
    }


@app.post("/calculate-proficiency")
async def calculate_proficiency_endpoint(
    accuracy: float = Form(...),
    speed: float = Form(...),
    prosody: float = Form(...),
    comprehension: float = Form(...),
) -> dict[str, Any]:
    return calculate_reading_proficiency(
        accuracy=accuracy,
        speed=speed,
        prosody=prosody,
        comprehension=comprehension,
    )


@app.post("/analyze")
async def analyze_endpoint(
    file: UploadFile = File(
        ...,
        description="WAV, MP3, M4A, AAC, FLAC, OGG, OPUS, WebM, MP4, etc.",
    ),
    reference_text: str | None = Form(default=None),
    constrain_vocabulary: bool = Form(
        default=False,
        description=(
            "Optional. Passes expected vocabulary as a prompt/grammar hint. "
            "Leave false for unbiased reading assessment; enabling can inflate accuracy."
        ),
    ),
    comprehension_score: float | None = Form(
        default=None,
        description=(
            "Optional comprehension score from 0-100. "
            "If omitted, reading proficiency waits for the comprehension activity."
        ),
    ),
) -> dict[str, Any]:
    request_start = time.perf_counter()
    filename = file.filename or "upload.bin"
    suffix = Path(filename).suffix[:12] or ".bin"

    try:
        with tempfile.TemporaryDirectory(prefix="reading-audio-") as temp_dir:
            temp_directory = Path(temp_dir)
            original_path = temp_directory / f"input{suffix}"
            wav_path = temp_directory / "normalized.wav"

            await save_upload_limited(file, original_path)

            conversion_start = time.perf_counter()
            await run_in_threadpool(convert_to_wav, original_path, wav_path)
            conversion_ms = (time.perf_counter() - conversion_start) * 1000

            result = await run_in_threadpool(
                analyze_wav,
                wav_path,
                reference_text,
                constrain_vocabulary,
            )

            accuracy_score = (result.get("accuracy") or {}).get("accuracy_score")
            speed_score = (result.get("speed") or {}).get("speed_score")
            prosody_score = (result.get("prosody") or {}).get("prosody_score")

            result["reading_proficiency"] = calculate_reading_proficiency(
                accuracy=accuracy_score,
                speed=speed_score,
                prosody=prosody_score,
                comprehension=comprehension_score,
            )

            request_ms = (time.perf_counter() - request_start) * 1000
            result["timing"]["audio_conversion_ms"] = round(conversion_ms)
            result["timing"]["total_server_ms"] = round(request_ms)

            result["input"] = {
                "filename": filename,
                "content_type": file.content_type,
                "normalized_format": "wav/pcm_s16le/mono/16000Hz",
                "comprehension_score": round_or_none(comprehension_score),
            }

            return result

    except HTTPException:
        raise

    except GroqRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=422,
            detail="Audio conversion timed out.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {type(exc).__name__}: {exc}",
        ) from exc

    finally:
        await file.close()
