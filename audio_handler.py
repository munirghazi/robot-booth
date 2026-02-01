"""
Audio handling for the Interactive Charity Booth Robot.

STT Providers:
- OpenAI Whisper API (online, high accuracy)
- Vosk (offline, privacy-friendly)
- Google Speech Recognition (online, free)

TTS Providers:
- ElevenLabs (premium, natural voices)
- OpenAI TTS (high quality)
- Edge TTS (free, good quality)
- pyttsx3 (offline, system voices)

Includes noise reduction, voice activity detection, and audio processing.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import wave
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Callable, List, Tuple, Dict

import numpy as np

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False
    print("[Warning] sounddevice not installed. Audio recording disabled.")

try:
    warnings.filterwarnings(
        "ignore",
        message="Couldn't find ffmpeg or avconv.*",
        category=RuntimeWarning
    )
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

# Pygame is imported lazily to avoid conflicts with PyQt6
HAS_PYGAME = False
_PYGAME_INITIALIZED = False
_pygame_module = None

def _ensure_pygame_init():
    """Import and initialize pygame mixer on first use (lazy to avoid conflicts with Qt)."""
    global HAS_PYGAME, _PYGAME_INITIALIZED, _pygame_module
    
    if _PYGAME_INITIALIZED:
        return True
    
    if _pygame_module is None:
        try:
            import pygame as pg
            _pygame_module = pg
            HAS_PYGAME = True
        except ImportError:
            HAS_PYGAME = False
            return False
    
    if HAS_PYGAME and not _PYGAME_INITIALIZED:
        try:
            # Check if already initialized (e.g., by GUI main thread)
            if _pygame_module.mixer.get_init():
                _PYGAME_INITIALIZED = True
            else:
                _pygame_module.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
                _PYGAME_INITIALIZED = True
        except Exception:
            pass
    
    return _PYGAME_INITIALIZED

from config import CONFIG


# ===========================================
# Audio Configuration
# ===========================================

@dataclass
class AudioConfig:
    """Audio recording and processing configuration."""
    sample_rate: int = 16000
    channels: int = 1
    dtype: type = np.int16
    chunk_size: int = 1024
    
    # Noise handling
    noise_reduce: bool = True
    noise_floor: float = 0.01
    target_rms: float = 0.08
    
    # Voice Activity Detection
    vad_enabled: bool = True
    silence_threshold: float = 0.015
    speech_threshold_mult: float = 3.0
    min_speech_duration: float = 0.3
    silence_duration: float = 2.0
    
    # Recording limits
    max_recording_sec: float = 30.0
    prebuffer_sec: float = 0.3


# Default config from environment
AUDIO_CONFIG = AudioConfig(
    sample_rate=int(os.getenv("BOOTH_SAMPLE_RATE", "16000")),
    silence_threshold=float(os.getenv("BOOTH_SILENCE_THRESHOLD", "0.015")),
    silence_duration=float(os.getenv("BOOTH_SILENCE_DURATION", "2.0")),
    max_recording_sec=float(os.getenv("BOOTH_MAX_RECORDING_SEC", "30.0")),
)


# ===========================================
# Audio Processing Utilities
# ===========================================

class AudioProcessor:
    """Audio processing utilities for noise reduction and normalization."""
    
    @staticmethod
    def calculate_rms(audio: np.ndarray) -> float:
        """Calculate Root Mean Square of audio signal."""
        if audio.size == 0:
            return 0.0
        floats = audio.astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(np.square(floats))))
    
    @staticmethod
    def calculate_db(audio: np.ndarray) -> float:
        """Calculate decibel level of audio signal."""
        rms = AudioProcessor.calculate_rms(audio)
        if rms <= 0:
            return -100.0
        return 20 * np.log10(rms)
    
    @staticmethod
    def normalize_audio(
        audio: np.ndarray,
        target_rms: float = 0.08
    ) -> np.ndarray:
        """Normalize audio to target RMS level."""
        if audio.size == 0:
            return audio
        
        floats = audio.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(floats))))
        
        if rms < 1e-6:
            return audio
        
        gain = target_rms / rms
        gain = min(gain, 10.0)
        
        floats = np.clip(floats * gain, -1.0, 1.0)
        return (floats * 32767.0).astype(np.int16)
    
    @staticmethod
    def apply_noise_gate(
        audio: np.ndarray,
        threshold: float = 0.01
    ) -> np.ndarray:
        """Apply noise gate to reduce background noise."""
        if audio.size == 0:
            return audio
        
        floats = audio.astype(np.float32) / 32768.0
        abs_signal = np.abs(floats)
        gate = (abs_signal > threshold).astype(np.float32)
        floats = floats * gate
        
        return (floats * 32767.0).astype(np.int16)
    
    @staticmethod
    def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
        """Remove DC offset from audio signal."""
        if audio.size == 0:
            return audio
        floats = audio.astype(np.float32)
        floats = floats - np.mean(floats)
        return floats.astype(np.int16)
    
    @staticmethod
    def apply_high_pass_filter(
        audio: np.ndarray,
        cutoff_hz: float = 80.0,
        sample_rate: int = 16000
    ) -> np.ndarray:
        """Apply high-pass filter to remove low-frequency rumble."""
        if audio.size == 0:
            return audio
        
        try:
            from scipy.signal import butter, filtfilt
            
            nyquist = sample_rate / 2
            normalized_cutoff = cutoff_hz / nyquist
            b, a = butter(2, normalized_cutoff, btype='high')
            
            floats = audio.astype(np.float32) / 32768.0
            filtered = filtfilt(b, a, floats)
            
            return (np.clip(filtered, -1, 1) * 32767).astype(np.int16)
        except ImportError:
            return audio
    
    @staticmethod
    def estimate_noise_floor(
        audio: np.ndarray,
        frame_size: int = 400,
        percentile: float = 10
    ) -> float:
        """Estimate noise floor from audio."""
        if audio.size < frame_size:
            return AudioProcessor.calculate_rms(audio)
        
        num_frames = audio.size // frame_size
        frames = audio[:num_frames * frame_size].reshape(num_frames, frame_size)
        
        rms_values = [AudioProcessor.calculate_rms(frame) for frame in frames]
        return float(np.percentile(rms_values, percentile))


# ===========================================
# Voice Activity Detection
# ===========================================

class VoiceActivityDetector:
    """Detects voice activity in audio stream."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: float = 30,
        silence_threshold: float = 0.015,
        speech_threshold_mult: float = 3.0
    ):
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.silence_threshold = silence_threshold
        self.speech_threshold_mult = speech_threshold_mult
        
        self.noise_floor = silence_threshold
        self.noise_samples: List[float] = []
        self.noise_calibration_frames = 10
        
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
    
    def calibrate_noise(self, audio: np.ndarray) -> float:
        """Calibrate noise floor from audio sample."""
        rms = AudioProcessor.calculate_rms(audio)
        self.noise_samples.append(rms)
        
        if len(self.noise_samples) >= self.noise_calibration_frames:
            self.noise_floor = max(
                self.silence_threshold,
                float(np.median(self.noise_samples))
            )
            self.noise_samples = self.noise_samples[-self.noise_calibration_frames:]
        
        return self.noise_floor
    
    def get_threshold(self) -> float:
        """Get current speech detection threshold."""
        return max(
            self.silence_threshold,
            self.noise_floor * self.speech_threshold_mult
        )
    
    def process_frame(self, frame: np.ndarray) -> bool:
        """Process audio frame and return True if speech detected."""
        rms = AudioProcessor.calculate_rms(frame)
        threshold = self.get_threshold()
        
        if rms >= threshold:
            self.speech_frames += 1
            self.silence_frames = 0
            self.is_speech = True
        else:
            self.silence_frames += 1
            if self.silence_frames > 3:
                self.is_speech = False
        
        return self.is_speech
    
    def reset(self):
        """Reset VAD state."""
        self.is_speech = False
        self.speech_frames = 0
        self.silence_frames = 0


# ===========================================
# STT Provider Base Class
# ===========================================

class STTProvider(ABC):
    """Abstract base class for Speech-to-Text providers."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @property
    @abstractmethod
    def is_online(self) -> bool:
        pass
    
    @abstractmethod
    def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str = "ar"
    ) -> Optional[str]:
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        pass


# ===========================================
# Whisper API Provider (Online)
# ===========================================

class WhisperAPIProvider(STTProvider):
    """OpenAI Whisper API for high-accuracy transcription."""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_STT_MODEL", "whisper-1")
        self._client = None
    
    @property
    def name(self) -> str:
        return "Whisper API"
    
    @property
    def is_online(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        return bool(self.api_key)
    
    @property
    def client(self):
        if self._client is None and self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                pass
        return self._client
    
    def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str = "ar"
    ) -> Optional[str]:
        if not self.client:
            return None
        
        wav_bytes = self._to_wav(audio_data, sample_rate)
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "audio.wav"
        
        try:
            response = self.client.audio.transcriptions.create(
                model=self.model,
                file=audio_file,
                language=language.split("-")[0],
                response_format="text"
            )
            
            text = response.strip() if isinstance(response, str) else str(response).strip()
            return text if text else None
            
        except Exception as e:
            print(f"[WhisperAPI] Error: {e}")
            return None
    
    def _to_wav(self, raw_bytes: bytes, sample_rate: int) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)
        return buffer.getvalue()


# ===========================================
# Vosk Provider (Offline)
# ===========================================

class VoskProvider(STTProvider):
    """Vosk offline speech recognition."""
    
    MODEL_PATHS = [
        "models/vosk-model-ar",
        "vosk-model-ar",
        os.path.expanduser("~/.vosk/vosk-model-ar"),
    ]
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path or os.getenv("VOSK_MODEL_PATH")
        self._model = None
        self._available = None
    
    @property
    def name(self) -> str:
        return "Vosk (Offline)"
    
    @property
    def is_online(self) -> bool:
        return False
    
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        
        try:
            import vosk
        except ImportError:
            self._available = False
            return False
        
        if not self.model_path:
            for path in self.MODEL_PATHS:
                if os.path.exists(path):
                    self.model_path = path
                    break
        
        if not self.model_path or not os.path.exists(self.model_path):
            self._available = False
            return False
        
        self._available = True
        return True
    
    def _load_model(self) -> bool:
        if self._model is not None:
            return True
        
        if not self.is_available():
            return False
        
        try:
            import vosk
            vosk.SetLogLevel(-1)
            self._model = vosk.Model(self.model_path)
            return True
        except Exception as e:
            print(f"[Vosk] Failed to load model: {e}")
            return False
    
    def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str = "ar"
    ) -> Optional[str]:
        if not self._load_model():
            return None
        
        try:
            import vosk
            
            recognizer = vosk.KaldiRecognizer(self._model, sample_rate)
            recognizer.SetWords(True)
            
            chunk_size = 4000
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                recognizer.AcceptWaveform(chunk)
            
            result = json.loads(recognizer.FinalResult())
            text = result.get("text", "").strip()
            
            return text if text else None
            
        except Exception as e:
            print(f"[Vosk] Error: {e}")
            return None


# ===========================================
# Google Speech Recognition Provider
# ===========================================

class GoogleSTTProvider(STTProvider):
    """Google Web Speech API (free, online)."""
    
    def __init__(self):
        self.languages = ["ar-SA", "ar-AE", "ar-EG", "ar"]
        self._recognizer = None
    
    @property
    def name(self) -> str:
        return "Google Speech"
    
    @property
    def is_online(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        try:
            import speech_recognition
            return True
        except ImportError:
            return False
    
    @property
    def recognizer(self):
        if self._recognizer is None:
            try:
                import speech_recognition as sr
                self._recognizer = sr.Recognizer()
            except ImportError:
                pass
        return self._recognizer
    
    def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str = "ar"
    ) -> Optional[str]:
        if not self.recognizer:
            return None
        
        try:
            import speech_recognition as sr
            
            audio = sr.AudioData(audio_data, sample_rate, 2)
            
            languages_to_try = [language] if language not in self.languages else []
            languages_to_try.extend(self.languages)
            
            for lang in languages_to_try:
                try:
                    result = self.recognizer.recognize_google(
                        audio, language=lang, show_all=True
                    )
                    
                    if isinstance(result, dict):
                        alternatives = result.get("alternative", [])
                        for alt in alternatives:
                            text = alt.get("transcript", "").strip()
                            if text:
                                return text
                    elif isinstance(result, str) and result.strip():
                        return result.strip()
                        
                except Exception:
                    continue
            
            return None
            
        except Exception as e:
            print(f"[GoogleSTT] Error: {e}")
            return None


# ===========================================
# TTS Provider Base Class
# ===========================================

class TTSProvider(ABC):
    """Abstract base class for Text-to-Speech providers."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        pass
    
    @property
    @abstractmethod
    def is_online(self) -> bool:
        """Whether provider requires internet."""
        pass
    
    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to speak
            voice: Voice ID or name
            output_path: Optional path for output file
            
        Returns:
            Path to generated audio file or None if failed
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is available."""
        pass
    
    @abstractmethod
    def get_voices(self) -> List[Dict[str, str]]:
        """Get available voices."""
        pass


# ===========================================
# ElevenLabs TTS Provider (Premium)
# ===========================================

class ElevenLabsTTSProvider(TTSProvider):
    """
    ElevenLabs premium TTS with natural, expressive voices.
    Requires ELEVENLABS_API_KEY environment variable.
    """
    
    # Popular Arabic/multilingual voices
    DEFAULT_VOICES = {
        "rachel": "21m00Tcm4TlvDq8ikWAM",  # Female, calm
        "domi": "AZnzlk1XvdvUeBnXmlld",     # Female, expressive
        "bella": "EXAVITQu4vr4xnSDxMaL",    # Female, soft
        "josh": "TxGEqnHWrfWFTfGW9XjX",     # Male, deep
        "adam": "pNInz6obpgDQGcFmaJgB",     # Male, warm
        "sam": "yoZ06aMxZJJ28mfd3POQ",      # Male, narrative
    }
    
    def __init__(self):
        self.api_key = os.getenv("ELEVENLABS_API_KEY")
        self.default_voice_id = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
        self.model_id = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
        self.stability = float(os.getenv("ELEVENLABS_STABILITY", "0.5"))
        self.similarity_boost = float(os.getenv("ELEVENLABS_SIMILARITY", "0.75"))
        self._client = None
    
    @property
    def name(self) -> str:
        return "ElevenLabs"
    
    @property
    def is_online(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        if not self.api_key:
            return False
        try:
            from elevenlabs.client import ElevenLabs
            return True
        except ImportError:
            return False
    
    @property
    def client(self):
        if self._client is None and self.api_key:
            try:
                from elevenlabs.client import ElevenLabs
                self._client = ElevenLabs(api_key=self.api_key)
            except ImportError:
                pass
        return self._client
    
    def get_voices(self) -> List[Dict[str, str]]:
        """Get available voices from ElevenLabs."""
        voices = []
        
        # Add default voices
        for name, voice_id in self.DEFAULT_VOICES.items():
            voices.append({"id": voice_id, "name": name, "provider": "elevenlabs"})
        
        # Try to fetch from API
        if self.client:
            try:
                api_voices = self.client.voices.get_all()
                for v in api_voices.voices:
                    voices.append({
                        "id": v.voice_id,
                        "name": v.name,
                        "provider": "elevenlabs",
                        "category": getattr(v, 'category', 'custom')
                    })
            except Exception:
                pass
        
        return voices
    
    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        if not self.client:
            return None
        
        voice_id = voice or self.default_voice_id
        
        # Check if voice is a name from defaults
        if voice and voice.lower() in self.DEFAULT_VOICES:
            voice_id = self.DEFAULT_VOICES[voice.lower()]
        
        try:
            audio = self.client.generate(
                text=text,
                voice=voice_id,
                model=self.model_id,
                voice_settings={
                    "stability": self.stability,
                    "similarity_boost": self.similarity_boost
                }
            )
            
            # Save to file
            if output_path is None:
                fd, output_path = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
            
            with open(output_path, "wb") as f:
                for chunk in audio:
                    f.write(chunk)
            
            return output_path
            
        except Exception as e:
            print(f"[ElevenLabs] Error: {e}")
            return None


# ===========================================
# OpenAI TTS Provider
# ===========================================

class OpenAITTSProvider(TTSProvider):
    """
    OpenAI TTS with high-quality voices.
    Requires OPENAI_API_KEY environment variable.
    """
    
    VOICES = {
        "alloy": "Neutral, balanced voice",
        "echo": "Male, warm tone",
        "fable": "British accent, expressive",
        "onyx": "Deep, authoritative male",
        "nova": "Female, friendly",
        "shimmer": "Female, soft and clear"
    }
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_TTS_MODEL", "tts-1")  # or "tts-1-hd"
        self.default_voice = os.getenv("OPENAI_TTS_VOICE", "nova")
        self.speed = float(os.getenv("OPENAI_TTS_SPEED", "1.0"))
        self._client = None
    
    @property
    def name(self) -> str:
        return "OpenAI TTS"
    
    @property
    def is_online(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        if not self.api_key:
            return False
        try:
            from openai import OpenAI
            return True
        except ImportError:
            return False
    
    @property
    def client(self):
        if self._client is None and self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                pass
        return self._client
    
    def get_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": voice, "name": voice.title(), "description": desc, "provider": "openai"}
            for voice, desc in self.VOICES.items()
        ]
    
    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        if not self.client:
            return None
        
        voice = voice or self.default_voice
        
        # Validate voice
        if voice not in self.VOICES:
            voice = self.default_voice
        
        try:
            response = self.client.audio.speech.create(
                model=self.model,
                voice=voice,
                input=text,
                speed=self.speed
            )
            
            if output_path is None:
                fd, output_path = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
            
            response.stream_to_file(output_path)
            return output_path
            
        except Exception as e:
            print(f"[OpenAI TTS] Error: {e}")
            return None


# ===========================================
# Edge TTS Provider (Free)
# ===========================================

class EdgeTTSProvider(TTSProvider):
    """
    Microsoft Edge TTS (free, good quality).
    No API key required.
    """
    
    # Arabic voices
    ARABIC_VOICES = {
        # Gulf Arabic
        "ar-AE-FatimaNeural": "Gulf Arabic Female (Fatima)",
        "ar-AE-HamdanNeural": "Gulf Arabic Male (Hamdan)",
        # Saudi Arabic
        "ar-SA-ZariyahNeural": "Saudi Arabic Female (Zariyah)",
        "ar-SA-HamedNeural": "Saudi Arabic Male (Hamed)",
        # Egyptian Arabic
        "ar-EG-SalmaNeural": "Egyptian Arabic Female (Salma)",
        "ar-EG-ShakirNeural": "Egyptian Arabic Male (Shakir)",
        # MSA
        "ar-SY-AmanyNeural": "Syrian Arabic Female (Amany)",
        "ar-SY-LaithNeural": "Syrian Arabic Male (Laith)",
    }
    
    def __init__(self):
        self.default_voice = os.getenv("BOOTH_EDGE_VOICE", "ar-AE-FatimaNeural")
        self.rate = os.getenv("BOOTH_EDGE_RATE", "+0%")
        self.pitch = os.getenv("BOOTH_EDGE_PITCH", "+0Hz")
        self.volume = os.getenv("BOOTH_EDGE_VOLUME", "+0%")
    
    @property
    def name(self) -> str:
        return "Edge TTS"
    
    @property
    def is_online(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        try:
            import edge_tts
            return True
        except ImportError:
            return False
    
    def get_voices(self) -> List[Dict[str, str]]:
        voices = []
        for voice_id, desc in self.ARABIC_VOICES.items():
            voices.append({
                "id": voice_id,
                "name": desc,
                "provider": "edge",
                "language": voice_id.split("-")[0] + "-" + voice_id.split("-")[1]
            })
        return voices
    
    async def _synthesize_async(
        self,
        text: str,
        voice: str,
        output_path: str
    ) -> str:
        import edge_tts
        
        communicate = edge_tts.Communicate(
            text,
            voice,
            rate=self.rate,
            pitch=self.pitch,
            volume=self.volume
        )
        await communicate.save(output_path)
        return output_path
    
    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        if not self.is_available():
            return None
        
        voice = voice or self.default_voice
        
        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
        
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    asyncio.wait_for(
                        self._synthesize_async(text, voice, output_path),
                        timeout=30
                    )
                )
                return output_path
            finally:
                loop.close()
                
        except Exception as e:
            print(f"[Edge TTS] Error: {e}")
            return None


# ===========================================
# pyttsx3 TTS Provider (Offline)
# ===========================================

class Pyttsx3TTSProvider(TTSProvider):
    """
    pyttsx3 offline TTS using system voices.
    No internet required, uses SAPI5 (Windows), NSSpeechSynthesizer (Mac), espeak (Linux).
    """
    
    def __init__(self):
        self._engine = None
        self._voices = None
        self.default_rate = int(os.getenv("PYTTSX3_RATE", "150"))
        self.default_volume = float(os.getenv("PYTTSX3_VOLUME", "1.0"))
    
    @property
    def name(self) -> str:
        return "pyttsx3 (Offline)"
    
    @property
    def is_online(self) -> bool:
        return False
    
    def is_available(self) -> bool:
        try:
            import pyttsx3
            return True
        except ImportError:
            return False
    
    @property
    def engine(self):
        if self._engine is None:
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty('rate', self.default_rate)
                self._engine.setProperty('volume', self.default_volume)
            except Exception as e:
                print(f"[pyttsx3] Failed to initialize: {e}")
        return self._engine
    
    def get_voices(self) -> List[Dict[str, str]]:
        if self._voices is not None:
            return self._voices
        
        self._voices = []
        
        if not self.engine:
            return self._voices
        
        try:
            voices = self.engine.getProperty('voices')
            for v in voices:
                lang = ""
                if hasattr(v, 'languages') and v.languages:
                    lang = v.languages[0] if isinstance(v.languages[0], str) else str(v.languages[0])
                
                self._voices.append({
                    "id": v.id,
                    "name": v.name,
                    "provider": "pyttsx3",
                    "language": lang,
                    "gender": getattr(v, 'gender', 'unknown')
                })
        except Exception:
            pass
        
        return self._voices
    
    def set_voice(self, voice_id: str) -> bool:
        """Set the voice by ID."""
        if not self.engine:
            return False
        
        try:
            self.engine.setProperty('voice', voice_id)
            return True
        except Exception:
            return False
    
    def set_rate(self, rate: int) -> None:
        """Set speech rate (words per minute)."""
        if self.engine:
            self.engine.setProperty('rate', rate)
    
    def set_volume(self, volume: float) -> None:
        """Set volume (0.0 to 1.0)."""
        if self.engine:
            self.engine.setProperty('volume', max(0.0, min(1.0, volume)))
    
    def find_arabic_voice(self) -> Optional[str]:
        """Try to find an Arabic voice."""
        voices = self.get_voices()
        
        # Look for Arabic voices
        arabic_patterns = ["arabic", "ar-", "ar_", "ara"]
        for v in voices:
            name_lower = v.get("name", "").lower()
            lang_lower = v.get("language", "").lower()
            
            for pattern in arabic_patterns:
                if pattern in name_lower or pattern in lang_lower:
                    return v["id"]
        
        return None
    
    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        if not self.engine:
            return None
        
        # Set voice if provided
        if voice:
            self.set_voice(voice)
        
        if output_path is None:
            fd, output_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
        
        try:
            self.engine.save_to_file(text, output_path)
            self.engine.runAndWait()
            
            # Verify file was created
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return output_path
            return None
            
        except Exception as e:
            print(f"[pyttsx3] Error: {e}")
            return None
    
    def speak_direct(self, text: str, voice: Optional[str] = None) -> None:
        """Speak directly without saving to file (blocking)."""
        if not self.engine:
            return
        
        if voice:
            self.set_voice(voice)
        
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"[pyttsx3] Error: {e}")


# ===========================================
# Audio Player
# ===========================================

class AudioPlayer:
    """Cross-platform audio playback."""
    
    def __init__(self, use_pygame: bool = False):  # Disabled pygame by default for Qt compatibility
        self._use_pygame = use_pygame
        self._pygame_available = use_pygame
        self._current_file: Optional[str] = None
        self._playsound_available = self._check_playsound()
    
    def _check_playsound(self) -> bool:
        """Check if playsound is available."""
        try:
            from playsound import playsound
            return True
        except ImportError:
            return False
    
    def play(self, audio_path: str, blocking: bool = True, delete_after: bool = True) -> bool:
        """
        Play audio file.
        
        Args:
            audio_path: Path to audio file
            blocking: Wait for playback to complete
            delete_after: Delete file after playback
            
        Returns:
            True if playback successful
        """
        if not os.path.exists(audio_path):
            return False
        
        self._current_file = audio_path
        success = False
        
        try:
            # Try playsound first (works well with PyQt6)
            if self._playsound_available:
                success = self._play_playsound(audio_path, blocking)
            elif self._pygame_available:
                success = self._play_pygame(audio_path, blocking)
            elif HAS_SOUNDDEVICE and HAS_PYDUB:
                success = self._play_sounddevice(audio_path, blocking)
            else:
                success = self._play_system(audio_path, blocking)
        finally:
            if delete_after and success:
                self._cleanup(audio_path)
        
        return success
    
    def _play_playsound(self, path: str, blocking: bool) -> bool:
        """Play using playsound library."""
        try:
            from playsound import playsound
            playsound(path, block=blocking)
            return True
        except Exception:
            return False
    
    def _play_pygame(self, path: str, blocking: bool) -> bool:
        """Play using pygame."""
        try:
            if not _ensure_pygame_init():
                return False
            
            _pygame_module.mixer.music.load(path)
            _pygame_module.mixer.music.play()
            
            if blocking:
                while _pygame_module.mixer.music.get_busy():
                    _pygame_module.time.wait(100)
            
            return True
        except Exception:
            return False
    
    def _play_sounddevice(self, path: str, blocking: bool) -> bool:
        """Play using sounddevice + pydub."""
        try:
            audio = AudioSegment.from_file(path)
            samples = np.array(audio.get_array_of_samples())
            
            # Handle stereo
            if audio.channels == 2:
                samples = samples.reshape((-1, 2))
            
            sd.play(samples, audio.frame_rate)
            
            if blocking:
                sd.wait()
            
            return True
        except Exception as e:
            print(f"[AudioPlayer] Sounddevice error: {e}")
            return False
    
    def _play_system(self, path: str, blocking: bool) -> bool:
        """Play using system command."""
        import subprocess
        
        commands = []
        if sys.platform == "darwin":
            commands = [["afplay", path]]
        elif sys.platform == "win32":
            # Use PowerShell to play
            commands = [
                ["powershell", "-c", f"(New-Object Media.SoundPlayer '{path}').PlaySync()"]
            ]
        else:
            commands = [
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                ["mpg123", "-q", path],
                ["aplay", path]
            ]
        
        for cmd in commands:
            try:
                if blocking:
                    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
                else:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:
                continue
        
        return False
    
    def _cleanup(self, path: str) -> None:
        """Clean up audio file."""
        try:
            if os.path.exists(path):
                os.unlink(path)
        except Exception:
            pass
    
    def stop(self) -> None:
        """Stop current playback."""
        if self._pygame_available and _PYGAME_INITIALIZED and _pygame_module:
            try:
                _pygame_module.mixer.music.stop()
            except Exception:
                pass


# ===========================================
# Audio Recorder
# ===========================================

class AudioRecorder:
    """Records audio from microphone with VAD."""
    
    def __init__(self, config: AudioConfig = None):
        self.config = config or AUDIO_CONFIG
        self.vad = VoiceActivityDetector(
            sample_rate=self.config.sample_rate,
            silence_threshold=self.config.silence_threshold,
            speech_threshold_mult=self.config.speech_threshold_mult
        )
    
    def record_fixed(self, duration_sec: float) -> Tuple[bytes, int]:
        """Record for fixed duration."""
        if not HAS_SOUNDDEVICE:
            return b"", self.config.sample_rate
        
        duration = duration_sec + self.config.prebuffer_sec
        samples = int(self.config.sample_rate * duration)
        
        print(f"[Recorder] Recording {duration_sec}s...")
        
        recording = sd.rec(
            samples,
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype
        )
        sd.wait()
        
        audio = recording.flatten()
        
        if self.config.noise_reduce:
            audio = AudioProcessor.remove_dc_offset(audio)
            audio = AudioProcessor.normalize_audio(audio, self.config.target_rms)
        
        return audio.tobytes(), self.config.sample_rate
    
    def record_until_silence(
        self,
        max_duration_sec: float = None,
        silence_duration_sec: float = None,
        on_audio_level: Callable[[float], None] = None
    ) -> Tuple[bytes, int]:
        """Record until silence detected."""
        if not HAS_SOUNDDEVICE:
            return b"", self.config.sample_rate
        
        max_duration = max_duration_sec or self.config.max_recording_sec
        silence_duration = silence_duration_sec or self.config.silence_duration
        
        sample_rate = self.config.sample_rate
        block_duration_sec = 0.1
        block_size = int(sample_rate * block_duration_sec)
        
        frames: List[np.ndarray] = []
        speech_detected = False
        silence_start: Optional[float] = None
        speech_start: Optional[float] = None
        calibration_count = 0
        
        start_time = time.time()
        
        with sd.InputStream(
            samplerate=sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype,
            blocksize=block_size
        ) as stream:
            while True:
                elapsed = time.time() - start_time
                if elapsed >= max_duration:
                    break
                
                block, _ = stream.read(block_size)
                block = block.flatten()
                frames.append(block.copy())
                
                rms = AudioProcessor.calculate_rms(block)
                
                if on_audio_level:
                    on_audio_level(min(1.0, rms * 10))
                
                if calibration_count < 5:
                    self.vad.calibrate_noise(block)
                    calibration_count += 1
                    continue
                
                threshold = self.vad.get_threshold()
                now = time.time()
                
                if rms >= threshold:
                    speech_detected = True
                    if speech_start is None:
                        speech_start = now
                    silence_start = None
                else:
                    if speech_detected:
                        if silence_start is None:
                            silence_start = now
                        elif (now - silence_start) >= silence_duration:
                            break
        
        if not frames:
            return b"", sample_rate
        
        audio = np.concatenate(frames)
        
        if self.config.noise_reduce:
            audio = AudioProcessor.remove_dc_offset(audio)
            audio = AudioProcessor.normalize_audio(audio, self.config.target_rms)
        
        return audio.tobytes(), sample_rate
    
    def get_noise_level(self, duration_sec: float = 0.5) -> float:
        """Get ambient noise level."""
        if not HAS_SOUNDDEVICE:
            return 0.0
        
        samples = int(self.config.sample_rate * duration_sec)
        recording = sd.rec(
            samples,
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype=self.config.dtype
        )
        sd.wait()
        
        return AudioProcessor.estimate_noise_floor(recording.flatten())


# ===========================================
# Main Audio Handler
# ===========================================

class STTMode(Enum):
    """STT provider mode."""
    AUTO = "auto"
    WHISPER = "whisper"
    VOSK = "vosk"
    GOOGLE = "google"


class TTSMode(Enum):
    """TTS provider mode."""
    AUTO = "auto"
    ELEVENLABS = "elevenlabs"
    OPENAI = "openai"
    EDGE = "edge"
    PYTTSX3 = "pyttsx3"


class AudioHandler:
    """
    Main audio handler class.
    Unified interface for STT, TTS, recording, and playback.
    """
    
    def __init__(
        self,
        stt_mode: STTMode = STTMode.AUTO,
        tts_mode: TTSMode = TTSMode.AUTO,
        config: AudioConfig = None
    ):
        self.config = config or AUDIO_CONFIG
        self.stt_mode = stt_mode
        self.tts_mode = tts_mode
        
        self.recorder = AudioRecorder(self.config)
        self.player = AudioPlayer()
        
        self._stt_provider: Optional[STTProvider] = None
        self._tts_provider: Optional[TTSProvider] = None
        
        self._init_stt()
        self._init_tts()
    
    def _init_stt(self) -> None:
        """Initialize STT provider."""
        providers: List[STTProvider] = []
        
        if self.stt_mode == STTMode.AUTO:
            providers = [WhisperAPIProvider(), VoskProvider(), GoogleSTTProvider()]
        elif self.stt_mode == STTMode.WHISPER:
            providers = [WhisperAPIProvider()]
        elif self.stt_mode == STTMode.VOSK:
            providers = [VoskProvider()]
        elif self.stt_mode == STTMode.GOOGLE:
            providers = [GoogleSTTProvider()]
        
        for provider in providers:
            if provider.is_available():
                self._stt_provider = provider
                mode = "online" if provider.is_online else "offline"
                print(f"[AudioHandler] STT: {provider.name} ({mode})")
                return
        
        print("[AudioHandler] Warning: No STT provider available")
    
    def _init_tts(self) -> None:
        """Initialize TTS provider."""
        providers: List[TTSProvider] = []
        
        if self.tts_mode == TTSMode.AUTO:
            # Priority: ElevenLabs > OpenAI > Edge > pyttsx3
            providers = [
                ElevenLabsTTSProvider(),
                OpenAITTSProvider(),
                EdgeTTSProvider(),
                Pyttsx3TTSProvider()
            ]
        elif self.tts_mode == TTSMode.ELEVENLABS:
            providers = [ElevenLabsTTSProvider()]
        elif self.tts_mode == TTSMode.OPENAI:
            providers = [OpenAITTSProvider()]
        elif self.tts_mode == TTSMode.EDGE:
            providers = [EdgeTTSProvider()]
        elif self.tts_mode == TTSMode.PYTTSX3:
            providers = [Pyttsx3TTSProvider()]
        
        for provider in providers:
            if provider.is_available():
                self._tts_provider = provider
                mode = "online" if provider.is_online else "offline"
                print(f"[AudioHandler] TTS: {provider.name} ({mode})")
                return
        
        print("[AudioHandler] Warning: No TTS provider available")
    
    @property
    def stt_provider(self) -> Optional[STTProvider]:
        return self._stt_provider
    
    @property
    def tts_provider(self) -> Optional[TTSProvider]:
        return self._tts_provider
    
    # ===========================================
    # Recording Methods
    # ===========================================
    
    def record(self, duration_sec: float = 5.0) -> Tuple[bytes, int]:
        """Record for fixed duration."""
        return self.recorder.record_fixed(duration_sec)
    
    def record_until_silence(
        self,
        max_sec: float = None,
        silence_sec: float = None,
        on_level: Callable[[float], None] = None
    ) -> Tuple[bytes, int]:
        """Record until silence."""
        return self.recorder.record_until_silence(max_sec, silence_sec, on_level)
    
    def get_ambient_noise(self) -> float:
        """Get ambient noise level."""
        return self.recorder.get_noise_level()
    
    # ===========================================
    # STT Methods
    # ===========================================
    
    def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str = "ar"
    ) -> Optional[str]:
        """Transcribe audio to text."""
        if not self._stt_provider:
            return None
        return self._stt_provider.transcribe(audio_data, sample_rate, language)
    
    def listen(
        self,
        max_sec: float = 15.0,
        silence_sec: float = None,
        language: str = "ar"
    ) -> Optional[str]:
        """Record and transcribe speech."""
        audio_data, sample_rate = self.record_until_silence(max_sec, silence_sec)
        if not audio_data:
            return None
        return self.transcribe(audio_data, sample_rate, language)
    
    def listen_yes_no(
        self,
        timeout_sec: float = 8.0,
        language: str = "ar"
    ) -> Optional[bool]:
        """Listen for yes/no."""
        text = self.listen(max_sec=timeout_sec, silence_sec=2.0, language=language)
        
        if not text:
            return None
        
        text_lower = text.lower()
        
        yes_words = [
            "نعم", "اي", "إي", "ايه", "ايوه", "أيوه", "آه",
            "موافق", "تمام", "اوكي", "أوكي", "صح", "ابشر", "أكيد"
        ]
        no_words = [
            "لا", "لأ", "لاء", "كلا", "مو", "ما أبي", "ما ودي"
        ]
        
        for word in yes_words:
            if word in text:
                return True
        for word in no_words:
            if word in text:
                return False
        
        if any(w in text_lower for w in ["yes", "yeah", "yep", "ok"]):
            return True
        if any(w in text_lower for w in ["no", "nope", "nah"]):
            return False
        
        return None
    
    # ===========================================
    # TTS Methods
    # ===========================================
    
    def speak(
        self,
        text: str,
        voice: Optional[str] = None,
        blocking: bool = True
    ) -> bool:
        """
        Speak text using TTS.
        
        Args:
            text: Text to speak
            voice: Voice ID or name
            blocking: Wait for speech to complete
            
        Returns:
            True if successful
        """
        if not self._tts_provider:
            print(f"[AudioHandler] No TTS provider, printing: {text}")
            return False
        
        audio_path = self._tts_provider.synthesize(text, voice)
        
        if not audio_path:
            print(f"[AudioHandler] TTS synthesis failed")
            return False
        
        return self.player.play(audio_path, blocking=blocking, delete_after=True)
    
    def get_available_voices(self) -> List[Dict[str, str]]:
        """Get available TTS voices."""
        if not self._tts_provider:
            return []
        return self._tts_provider.get_voices()
    
    def list_voices(self) -> None:
        """Print available voices."""
        voices = self.get_available_voices()
        
        if not voices:
            print("No voices available")
            return
        
        print(f"\n{'='*60}")
        print(f"Available Voices ({self._tts_provider.name})")
        print('='*60)
        
        for v in voices:
            print(f"  ID: {v.get('id', 'N/A')}")
            print(f"  Name: {v.get('name', 'N/A')}")
            if 'description' in v:
                print(f"  Description: {v['description']}")
            if 'language' in v:
                print(f"  Language: {v['language']}")
            print()
    
    # ===========================================
    # Utility Methods
    # ===========================================
    
    def test_microphone(self) -> bool:
        """Test microphone."""
        if not HAS_SOUNDDEVICE:
            print("[Test] sounddevice not available")
            return False
        
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]
            
            if not input_devices:
                print("[Test] No input devices found")
                return False
            
            print(f"[Test] Found {len(input_devices)} input device(s)")
            noise = self.get_ambient_noise()
            print(f"[Test] Ambient noise: {noise:.4f}")
            
            return True
        except Exception as e:
            print(f"[Test] Error: {e}")
            return False
    
    def test_stt(self, duration_sec: float = 3.0) -> Optional[str]:
        """Test STT."""
        print(f"[Test] Recording {duration_sec}s...")
        audio_data, sample_rate = self.record(duration_sec)
        
        if not audio_data:
            print("[Test] No audio recorded")
            return None
        
        print("[Test] Transcribing...")
        result = self.transcribe(audio_data, sample_rate)
        
        if result:
            print(f"[Test] Result: {result}")
        else:
            print("[Test] No transcription")
        
        return result
    
    def test_tts(self, text: str = "مرحبا، هذا اختبار للصوت") -> bool:
        """Test TTS."""
        print(f"[Test] Speaking: {text}")
        return self.speak(text)


# ===========================================
# Global Instance
# ===========================================

AUDIO_HANDLER = AudioHandler()


# ===========================================
# CLI Demo
# ===========================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Audio Handler Demo")
    print("=" * 60)
    
    handler = AUDIO_HANDLER
    
    # Show providers
    print(f"\nSTT Provider: {handler.stt_provider.name if handler.stt_provider else 'None'}")
    print(f"TTS Provider: {handler.tts_provider.name if handler.tts_provider else 'None'}")
    
    # List voices
    handler.list_voices()
    
    # Test microphone
    print("\n--- Microphone Test ---")
    handler.test_microphone()
    
    # Interactive menu
    print("\n--- Options ---")
    print("1. Test TTS (speak)")
    print("2. Test STT (listen)")
    print("3. List voices")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\nChoice (1-4): ").strip()
            
            if choice == "1":
                text = input("Text to speak (Arabic): ").strip()
                if text:
                    handler.speak(text)
                else:
                    handler.test_tts()
                    
            elif choice == "2":
                print("Speak now (3 seconds)...")
                handler.test_stt(3.0)
                
            elif choice == "3":
                handler.list_voices()
                
            elif choice == "4":
                break
                
        except KeyboardInterrupt:
            break
    
    print("\n" + "=" * 60)
