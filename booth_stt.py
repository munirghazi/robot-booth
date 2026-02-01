"""
Speech-to-text for the booth. Uses sounddevice for recording (no PyAudio/PortAudio)
and Google Web API for accent-robust recognition; supports Arabic and multiple accents.
Consent is assumed to be obtained before use.
"""
import re
import io
import json
import time
import requests
import speech_recognition as sr
import sounddevice as sd
import numpy as np

from booth_config import (
    STT_DEBUG,
    STT_INCLUDE_DEFAULT_LANG,
    STT_LANGS,
    STT_MAX_PHRASE_SEC,
    STT_MIN_SPEECH_SEC,
    STT_NOISE_CAL_SEC,
    STT_NORMALIZE_AUDIO,
    STT_PREBUFFER_SEC,
    STT_RETRIES,
    STT_RETRY_PHRASE_MULT,
    STT_SHOW_ALL,
    STT_TARGET_RMS,
    STT_SILENCE_SEC,
    STT_SILENCE_THRESHOLD,
    STT_SPEECH_MULT,
    STT_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_STT_MODEL,
)
from booth_profiler import PROFILER

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = np.int16


def _record_audio(duration_sec: float) -> tuple[bytes, int]:
    """Record from default microphone; returns (raw_bytes, sample_rate)."""
    duration_sec = max(0.1, duration_sec + STT_PREBUFFER_SEC)
    samples = int(SAMPLE_RATE * duration_sec)
    rec = sd.rec(samples, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE)
    sd.wait()
    if STT_NORMALIZE_AUDIO:
        rec = _normalize_audio(rec)
    return rec.tobytes(), SAMPLE_RATE


def _normalize_audio(samples: np.ndarray) -> np.ndarray:
    """Normalize audio to a target RMS to improve recognition in noisy rooms."""
    if samples.size == 0:
        return samples
    floats = samples.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(floats))))
    if rms < 1e-6:
        return samples
    gain = STT_TARGET_RMS / rms
    floats = np.clip(floats * gain, -1.0, 1.0)
    return (floats * 32767.0).astype(np.int16)


_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_EXT_ARABIC_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_phone_number(text: str | None) -> str | None:
    if not text:
        return None
    t = text.translate(_ARABIC_DIGITS).translate(_EXT_ARABIC_DIGITS)
    t = t.replace("plus", "+").replace("بلس", "+").replace("زائد", "+")
    t = re.sub(r"[^\d+]", "", t)
    return t if t else None


def _best_google_text(result) -> str | None:
    if isinstance(result, str):
        out = result.strip()
        return out or None
    if isinstance(result, dict):
        alternatives = result.get("alternative") or []
        for alt in alternatives:
            text = (alt.get("transcript") or "").strip()
            if text:
                return text
    return None


def listen_for_speech(timeout_sec: int = 5, phrase_limit_sec: int = 10, language: str = "ar-SA") -> str | None:
    """
    Listen for one phrase and return recognized text, or None if failed/silence.
    Uses sounddevice (no PyAudio). phrase_limit_sec = how long to record.
    ar-SA = Arabic (Saudi); Google handles Gulf/Egyptian/Levantine and other accents well.
    """
    langs = list(STT_LANGS)
    if STT_INCLUDE_DEFAULT_LANG and language and language not in langs:
        langs.insert(0, language)
    langs.append(None)

    for attempt in range(STT_RETRIES + 1):
        multiplier = (STT_RETRY_PHRASE_MULT ** attempt) if attempt > 0 else 1.0
        phrase_sec = min(int(phrase_limit_sec * multiplier), STT_MAX_PHRASE_SEC)
        duration = min(phrase_sec, timeout_sec + 2 + attempt)
        try:
            raw_bytes, rate = _record_audio(duration)
            if STT_PROVIDER == "whisper":
                text = _recognize_whisper(raw_bytes, rate, language=language)
                if text:
                    return text
                continue
            text = _recognize_google(raw_bytes, rate, langs, duration, attempt)
            if text:
                return text
        except Exception:
            continue
    return None


def listen_until_silence(max_sec: int = 15, silence_sec: float = 4.0, language: str = "ar-SA") -> str | None:
    """
    Record from mic until silence is detected for `silence_sec` seconds, or until `max_sec`.
    Returns recognized text, or None if nothing recognized.
    """
    sample_rate = SAMPLE_RATE
    block_sec = 0.1
    block_size = int(sample_rate * block_sec)
    frames = []
    speech_detected = False
    silence_start = None
    start = time.time()
    speech_start = None
    noise_rms = None
    noise_samples = []
    noise_needed_blocks = max(1, int(STT_NOISE_CAL_SEC / block_sec))

    with sd.InputStream(samplerate=sample_rate, channels=CHANNELS, dtype=DTYPE, blocksize=block_size) as stream:
        while True:
            block, _ = stream.read(block_size)
            frames.append(block.copy())
            floats = block.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(floats)))) if floats.size else 0.0
            now = time.time()

            if noise_rms is None:
                noise_samples.append(rms)
                if len(noise_samples) >= noise_needed_blocks:
                    noise_rms = max(1e-6, float(np.median(noise_samples)))
                continue

            threshold = max(STT_SILENCE_THRESHOLD, noise_rms * STT_SPEECH_MULT)

            if rms >= threshold:
                speech_detected = True
                if speech_start is None:
                    speech_start = now
                silence_start = None
            else:
                if speech_detected:
                    if silence_start is None:
                        silence_start = now
                    elif (now - silence_start) >= silence_sec and (speech_start and (now - speech_start) >= STT_MIN_SPEECH_SEC):
                        break

            if (now - start) >= max_sec:
                break

    if not frames:
        return None
    audio_np = np.concatenate(frames, axis=0)
    if STT_NORMALIZE_AUDIO:
        audio_np = _normalize_audio(audio_np)
    raw_bytes = audio_np.tobytes()

    if STT_PROVIDER == "whisper":
        return _recognize_whisper(raw_bytes, sample_rate, language=language)

    langs = list(STT_LANGS)
    if STT_INCLUDE_DEFAULT_LANG and language and language not in langs:
        langs.insert(0, language)
    langs.append(None)
    return _recognize_google(raw_bytes, sample_rate, langs, max_sec, attempt=0)


def _recognize_google(raw_bytes: bytes, rate: int, langs, duration: float, attempt: int) -> str | None:
    audio = sr.AudioData(raw_bytes, rate, 2)  # 2 = sample width in bytes (16-bit)
    r = sr.Recognizer()
    with PROFILER.span("stt.listen_for_speech", duration_sec=duration, attempt=attempt):
        for lang in langs:
            try:
                if STT_SHOW_ALL:
                    result = r.recognize_google(audio, language=lang, show_all=True) if lang else r.recognize_google(audio, show_all=True)
                    if STT_DEBUG:
                        try:
                            print(f"[STT DEBUG] lang={lang!r} result={json.dumps(result, ensure_ascii=True)}")
                        except Exception:
                            pass
                    text = _best_google_text(result)
                else:
                    text = r.recognize_google(audio, language=lang) if lang else r.recognize_google(audio)
                out = (text or "").strip()
                if out:
                    return out
            except (sr.UnknownValueError, sr.RequestError, UnicodeEncodeError):
                continue
    return None


def _recognize_whisper(raw_bytes: bytes, rate: int, language: str = "ar") -> str | None:
    if not OPENAI_API_KEY:
        return None
    wav_bytes = _to_wav_bytes(raw_bytes, rate)
    files = {"file": ("speech.wav", wav_bytes, "audio/wav")}
    data = {
        "model": OPENAI_STT_MODEL,
        "language": (language or "ar").split("-")[0],
        "response_format": "json",
    }
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    with PROFILER.span("stt.whisper"):
        try:
            resp = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
                timeout=20,
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
            text = (payload.get("text") or "").strip()
            return text or None
        except Exception:
            return None


def _to_wav_bytes(raw_bytes: bytes, rate: int) -> bytes:
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(raw_bytes)
    return buffer.getvalue()


def listen_yes_no(timeout_sec: int = 8, phrase_limit_sec: float = 2.5) -> bool | None:
    """Listen for consent. Uses short chunks so we respond quickly. نعم، أيوه، yes → True; لا، no → False."""
    # Shorter recording = faster response; we'll retry a few times if unclear
    text = listen_for_speech(timeout_sec=int(phrase_limit_sec) + 1, phrase_limit_sec=phrase_limit_sec)
    if not text:
        return None
    text_lower = normalize_text(text)
    # Debug: show what we heard
    print(f"[Heard]: {text}")
    yes_ar = (
        "نعم", "اي", "إي", "ايه", "ايوه", "أيوه",
        "موافق", "تمام", "اوكي", "أوكي", "ok",
        "ابشر", "أكيد",
    )
    no_ar = ("لا", "لأ", "لاء", "كلا", "مو موافق", "ما أبي", "ما ودي", "no", "non")
    for w in yes_ar:
        if w in text_lower or text_lower == w:
            return True
    for w in no_ar:
        if w in text_lower or text_lower == w:
            return False
    if "yes" in text_lower or "yeah" in text_lower or "yep" in text_lower:
        return True
    if "no" in text_lower or "nope" in text_lower:
        return False
    return None
