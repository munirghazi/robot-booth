"""
Centralized configuration for the booth robot.
Override values with environment variables where available.
"""
from __future__ import annotations

import os


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "y", "on")


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


# --- App behavior ---
CAMERA_INDEX = _env_int("BOOTH_CAMERA_INDEX", 0)
FACE_TOLERANCE = _env_float("BOOTH_FACE_TOLERANCE", 0.55)
FACE_STABLE_SEC = _env_float("BOOTH_FACE_STABLE_SEC", 0.8)
FACE_WAIT_TIMEOUT_SEC = _env_int("BOOTH_FACE_WAIT_TIMEOUT_SEC", 30)
CONSENT_ATTEMPTS = _env_int("BOOTH_CONSENT_ATTEMPTS", 4)

# --- Profiling ---
PROFILE_ENABLED = _env_bool("BOOTH_PROFILE", False)
PROFILE_LOG_PATH = os.getenv("BOOTH_PROFILE_LOG", "booth_profile.log")
PROFILE_LOG_EVERY_N_FRAMES = max(1, _env_int("BOOTH_PROFILE_EVERY_N_FRAMES", 60))

# --- STT tuning ---
STT_LANGS = [
    s.strip() for s in os.getenv("BOOTH_STT_LANGS", "ar-SA,ar-AE,ar-EG").split(",") if s.strip()
]
STT_INCLUDE_DEFAULT_LANG = _env_bool("BOOTH_STT_INCLUDE_DEFAULT", True)
STT_SHOW_ALL = _env_bool("BOOTH_STT_SHOW_ALL", True)
STT_NORMALIZE_AUDIO = _env_bool("BOOTH_STT_NORMALIZE_AUDIO", True)
STT_TARGET_RMS = _env_float("BOOTH_STT_TARGET_RMS", 0.08)
STT_PREBUFFER_SEC = _env_float("BOOTH_STT_PREBUFFER_SEC", 0.3)
STT_RETRIES = max(0, _env_int("BOOTH_STT_RETRIES", 2))
STT_RETRY_PHRASE_MULT = _env_float("BOOTH_STT_RETRY_PHRASE_MULT", 1.6)
STT_MAX_PHRASE_SEC = _env_int("BOOTH_STT_MAX_PHRASE_SEC", 12)
STT_DEBUG = _env_bool("BOOTH_STT_DEBUG", False)

# --- Optional external STT/TTS providers ---
STT_PROVIDER = os.getenv("BOOTH_STT_PROVIDER", "google")  # google | whisper
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_STT_MODEL = os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")

TTS_PROVIDER = os.getenv("BOOTH_TTS_PROVIDER", "edge")  # edge | elevenlabs
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
ELEVENLABS_MODEL_ID = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
ELEVENLABS_STABILITY = _env_float("ELEVENLABS_STABILITY", 0.4)
ELEVENLABS_SIMILARITY = _env_float("ELEVENLABS_SIMILARITY", 0.8)

# --- Edge TTS tuning ---
TTS_USE_SSML = _env_bool("BOOTH_TTS_USE_SSML", True)
TTS_RATE = os.getenv("BOOTH_TTS_RATE", "0%")       # e.g. "-5%", "+10%"
TTS_PITCH = os.getenv("BOOTH_TTS_PITCH", "-1st")   # e.g. "-1st", "+2st"
TTS_VOLUME = os.getenv("BOOTH_TTS_VOLUME", "0%")   # e.g. "-3dB", "+0%"

# --- Data & security ---
DATA_PATH = os.getenv("BOOTH_DATA_PATH", "booth_known_faces.json")
LEGACY_DATA_PATH = os.getenv("BOOTH_LEGACY_DATA_PATH", "booth_known_faces.pkl")
STORE_PHONE = _env_bool("BOOTH_STORE_PHONE", True)
DATA_ENCRYPTION_KEY = os.getenv("BOOTH_DATA_KEY")  # Fernet key (base64 urlsafe)
DATA_HMAC_KEY = os.getenv("BOOTH_DATA_HMAC_KEY")  # Any string; used for integrity
DATA_REQUIRE_HMAC = _env_bool("BOOTH_DATA_REQUIRE_HMAC", False)

# --- STT silence detection ---
STT_SILENCE_SEC = _env_float("BOOTH_STT_SILENCE_SEC", 4.0)
STT_SILENCE_THRESHOLD = _env_float("BOOTH_STT_SILENCE_THRESHOLD", 0.012)
STT_NOISE_CAL_SEC = _env_float("BOOTH_STT_NOISE_CAL_SEC", 0.6)
STT_SPEECH_MULT = _env_float("BOOTH_STT_SPEECH_MULT", 3.0)
STT_MIN_SPEECH_SEC = _env_float("BOOTH_STT_MIN_SPEECH_SEC", 0.4)
