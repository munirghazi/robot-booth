"""
Arabic text-to-speech for the booth using edge-tts.
Uses Egyptian Arabic voice by default; supports multiple Arabic accents.
"""
import asyncio
import os
import tempfile
import subprocess
import sys
import requests
import edge_tts

from booth_config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_MODEL_ID,
    ELEVENLABS_SIMILARITY,
    ELEVENLABS_STABILITY,
    ELEVENLABS_VOICE_ID,
    TTS_PROVIDER,
    TTS_USE_SSML,
    TTS_RATE,
    TTS_PITCH,
    TTS_VOLUME,
)
from booth_profiler import PROFILER
# Arabic voices (different accents) – edge-tts
VOICE_EGYPTIAN_F = "ar-EG-SalmaNeural"   # Egyptian female
VOICE_EGYPTIAN_M = "ar-EG-ShakirNeural"   # Egyptian male
VOICE_GULF_F = "ar-AE-FatimaNeural"       # Gulf female (closest available)
VOICE_GULF_M = "ar-AE-HamdanNeural"       # Gulf male (closest available)
VOICE_LEVANT = "ar-SY-LaithNeural"        # Levantine male
DEFAULT_VOICE = VOICE_GULF_F


async def _synthesize(text: str, voice: str = DEFAULT_VOICE) -> str:
    """Generate Arabic speech to a temp file; returns path."""
    to_speak = _wrap_ssml(text) if TTS_USE_SSML else text
    communicate = edge_tts.Communicate(to_speak, voice)
    fd, path = tempfile.mkstemp(suffix=".mp3")
    try:
        await communicate.save(path)
        return path
    except Exception:
        os.close(fd)
        raise


TTS_SYNTHESIS_TIMEOUT = 20  # seconds; edge-tts network call
TTS_PLAYBACK_TIMEOUT = 30   # seconds; afplay/ffplay


def _play_file(path: str) -> None:
    """Play audio file using system tools. Timeout so we never hang forever."""
    players = []
    if sys.platform == "darwin":
        players = [["afplay", path]]
    elif sys.platform == "linux":
        players = [["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], ["mpg123", "-q", path]]
    elif sys.platform == "win32":
        players = [
            ["powershell", "-NoProfile", "-Command", f"Start-Process -FilePath '{path}' -Wait"],
            ["cmd", "/c", "start", "/wait", "", path],
        ]
    else:
        players = [["xdg-open", path]]
    played = False
    for cmd in players:
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=TTS_PLAYBACK_TIMEOUT)
            played = True
            break
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            continue
    if not played:
        try:
            subprocess.run(["open", path] if sys.platform == "darwin" else ["xdg-open", path], check=False, timeout=2)
        except Exception:
            pass
    try:
        os.unlink(path)
    except Exception:
        pass


def speak_arabic(text: str, voice: str = DEFAULT_VOICE) -> None:
    """Speak Arabic text (blocking). Timeouts prevent freeze on network/audio hang."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        with PROFILER.span("tts.speak_arabic", text_len=len(text), voice=voice):
            if TTS_PROVIDER == "elevenlabs":
                path = _synthesize_elevenlabs(text)
            else:
                path = loop.run_until_complete(
                    asyncio.wait_for(_synthesize(text, voice), timeout=TTS_SYNTHESIS_TIMEOUT)
                )
            _play_file(path)
    except asyncio.TimeoutError:
        import warnings
        warnings.warn("TTS synthesis timed out (check network).", UserWarning)
    except Exception as e:
        import warnings
        warnings.warn(f"TTS failed: {e}", UserWarning)
    finally:
        loop.close()


def _synthesize_elevenlabs(text: str) -> str:
    if not ELEVENLABS_API_KEY:
        raise RuntimeError("ELEVENLABS_API_KEY is not set")
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "accept": "audio/mpeg",
        "content-type": "application/json",
    }
    payload = {
        "text": text,
        "model_id": ELEVENLABS_MODEL_ID,
        "voice_settings": {
            "stability": ELEVENLABS_STABILITY,
            "similarity_boost": ELEVENLABS_SIMILARITY,
        },
    }
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    with PROFILER.span("tts.elevenlabs"):
        resp = requests.post(url, headers=headers, json=payload, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError(f"ElevenLabs error: {resp.status_code}")
        with open(path, "wb") as f:
            f.write(resp.content)
    return path


def _wrap_ssml(text: str) -> str:
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        "<speak>"
        f"<prosody rate='{TTS_RATE}' pitch='{TTS_PITCH}' volume='{TTS_VOLUME}'>"
        f"{safe}"
        "</prosody>"
        "</speak>"
    )
