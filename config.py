"""
Configuration management for the Interactive Charity Booth Robot.

Centralizes all settings with environment variable overrides.
Settings are organized into logical groups:
- API Keys: External service credentials
- Camera: Face detection and video capture
- Audio: STT/TTS providers and processing
- Conversation: LLM and dialogue settings
- Database: Storage and file paths
- Privacy: GDPR compliance and data retention

Usage:
    from config import CONFIG
    
    # Access settings
    print(CONFIG.api.openai_key)
    print(CONFIG.audio.tts_provider)
    print(CONFIG.privacy.retention_days)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path

# Try to load .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ===========================================
# Environment Variable Helpers
# ===========================================

def _env(name: str, default: str = "") -> str:
    """Get string from environment variable."""
    return os.getenv(name, default)


def _env_bool(name: str, default: bool = False) -> bool:
    """Get boolean from environment variable."""
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "y", "on")


def _env_int(name: str, default: int = 0) -> int:
    """Get integer from environment variable."""
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_float(name: str, default: float = 0.0) -> float:
    """Get float from environment variable."""
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _env_list(name: str, default: List[str] = None, sep: str = ",") -> List[str]:
    """Get list from environment variable."""
    val = os.getenv(name)
    if val is None:
        return default or []
    return [item.strip() for item in val.split(sep) if item.strip()]


# ===========================================
# API Keys Configuration
# ===========================================

@dataclass
class APIKeysConfig:
    """External API keys and credentials."""
    
    # OpenAI - GPT, Whisper, TTS
    openai_key: Optional[str] = field(default_factory=lambda: _env("OPENAI_API_KEY") or None)
    openai_org: Optional[str] = field(default_factory=lambda: _env("OPENAI_ORG_ID") or None)
    
    # Anthropic - Claude
    anthropic_key: Optional[str] = field(default_factory=lambda: _env("ANTHROPIC_API_KEY") or None)
    
    # ElevenLabs - Premium TTS
    elevenlabs_key: Optional[str] = field(default_factory=lambda: _env("ELEVENLABS_API_KEY") or None)
    
    # AssemblyAI - Premium STT
    assemblyai_key: Optional[str] = field(default_factory=lambda: _env("ASSEMBLYAI_API_KEY") or None)
    
    # Google Cloud (optional)
    google_credentials_path: Optional[str] = field(default_factory=lambda: _env("GOOGLE_APPLICATION_CREDENTIALS") or None)
    
    @property
    def has_openai(self) -> bool:
        return bool(self.openai_key)
    
    @property
    def has_anthropic(self) -> bool:
        return bool(self.anthropic_key)
    
    @property
    def has_elevenlabs(self) -> bool:
        return bool(self.elevenlabs_key)
    
    @property
    def has_assemblyai(self) -> bool:
        return bool(self.assemblyai_key)
    
    def get_available_llm(self) -> str:
        """Get best available LLM provider."""
        if self.has_openai:
            return "openai"
        if self.has_anthropic:
            return "anthropic"
        return "fallback"
    
    def get_available_tts(self) -> str:
        """Get best available TTS provider."""
        if self.has_elevenlabs:
            return "elevenlabs"
        if self.has_openai:
            return "openai"
        return "edge"  # Free fallback
    
    def get_available_stt(self) -> str:
        """Get best available STT provider."""
        if self.has_openai:
            return "whisper"
        if self.has_assemblyai:
            return "assemblyai"
        return "google"  # Free fallback


# ===========================================
# Camera Configuration
# ===========================================

@dataclass
class CameraConfig:
    """Camera and face detection settings."""
    
    # Camera device
    index: int = field(default_factory=lambda: _env_int("BOOTH_CAMERA_INDEX", 0))
    frame_width: int = field(default_factory=lambda: _env_int("BOOTH_FRAME_WIDTH", 640))
    frame_height: int = field(default_factory=lambda: _env_int("BOOTH_FRAME_HEIGHT", 480))
    fps: int = field(default_factory=lambda: _env_int("BOOTH_FPS", 30))
    
    # Face detection
    face_tolerance: float = field(default_factory=lambda: _env_float("BOOTH_FACE_TOLERANCE", 0.55))
    face_stable_sec: float = field(default_factory=lambda: _env_float("BOOTH_FACE_STABLE_SEC", 0.8))
    face_wait_timeout: int = field(default_factory=lambda: _env_int("BOOTH_FACE_WAIT_TIMEOUT", 30))
    
    # Detection settings
    detection_model: str = field(default_factory=lambda: _env("BOOTH_DETECTION_MODEL", "hog"))  # hog | cnn
    num_jitters: int = field(default_factory=lambda: _env_int("BOOTH_NUM_JITTERS", 1))
    
    # Display
    show_preview: bool = field(default_factory=lambda: _env_bool("BOOTH_SHOW_PREVIEW", True))
    overlay_enabled: bool = field(default_factory=lambda: _env_bool("BOOTH_OVERLAY_ENABLED", True))


# ===========================================
# Audio Configuration
# ===========================================

@dataclass
class AudioConfig:
    """Audio recording and playback settings."""
    
    # General audio
    sample_rate: int = field(default_factory=lambda: _env_int("BOOTH_SAMPLE_RATE", 16000))
    channels: int = field(default_factory=lambda: _env_int("BOOTH_AUDIO_CHANNELS", 1))
    chunk_size: int = field(default_factory=lambda: _env_int("BOOTH_AUDIO_CHUNK_SIZE", 1024))
    default_language: str = field(default_factory=lambda: _env("BOOTH_DEFAULT_LANGUAGE", "ar-SA"))
    
    # Provider selection (auto | specific provider)
    tts_provider: str = field(default_factory=lambda: _env("BOOTH_TTS_PROVIDER", "auto"))
    stt_provider: str = field(default_factory=lambda: _env("BOOTH_STT_PROVIDER", "auto"))
    
    # Voice Activity Detection
    vad_enabled: bool = field(default_factory=lambda: _env_bool("BOOTH_VAD_ENABLED", True))
    silence_threshold: float = field(default_factory=lambda: _env_float("BOOTH_SILENCE_THRESHOLD", 0.015))
    silence_duration: float = field(default_factory=lambda: _env_float("BOOTH_SILENCE_DURATION", 2.0))
    min_speech_duration: float = field(default_factory=lambda: _env_float("BOOTH_MIN_SPEECH_DURATION", 0.3))
    speech_threshold_mult: float = field(default_factory=lambda: _env_float("BOOTH_SPEECH_THRESHOLD_MULT", 3.0))
    
    # Recording limits
    max_recording_sec: float = field(default_factory=lambda: _env_float("BOOTH_MAX_RECORDING_SEC", 30.0))
    prebuffer_sec: float = field(default_factory=lambda: _env_float("BOOTH_PREBUFFER_SEC", 0.3))
    
    # Noise handling
    noise_reduce: bool = field(default_factory=lambda: _env_bool("BOOTH_NOISE_REDUCE", True))
    noise_floor: float = field(default_factory=lambda: _env_float("BOOTH_NOISE_FLOOR", 0.01))
    target_rms: float = field(default_factory=lambda: _env_float("BOOTH_TARGET_RMS", 0.08))
    
    # Edge TTS (free)
    edge_voice: str = field(default_factory=lambda: _env("BOOTH_EDGE_VOICE", "ar-AE-FatimaNeural"))
    edge_rate: str = field(default_factory=lambda: _env("BOOTH_EDGE_RATE", "+0%"))
    edge_pitch: str = field(default_factory=lambda: _env("BOOTH_EDGE_PITCH", "+0Hz"))
    
    # OpenAI TTS
    openai_tts_model: str = field(default_factory=lambda: _env("OPENAI_TTS_MODEL", "tts-1"))
    openai_tts_voice: str = field(default_factory=lambda: _env("OPENAI_TTS_VOICE", "nova"))
    openai_tts_speed: float = field(default_factory=lambda: _env_float("OPENAI_TTS_SPEED", 1.0))
    
    # OpenAI STT (Whisper)
    openai_stt_model: str = field(default_factory=lambda: _env("OPENAI_STT_MODEL", "whisper-1"))
    
    # ElevenLabs TTS
    elevenlabs_voice_id: str = field(default_factory=lambda: _env("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL"))
    elevenlabs_model_id: str = field(default_factory=lambda: _env("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"))
    elevenlabs_stability: float = field(default_factory=lambda: _env_float("ELEVENLABS_STABILITY", 0.5))
    elevenlabs_similarity: float = field(default_factory=lambda: _env_float("ELEVENLABS_SIMILARITY", 0.75))
    
    # Vosk (offline STT)
    vosk_model_path: str = field(default_factory=lambda: _env("VOSK_MODEL_PATH", "models/vosk-model-ar"))
    
    # pyttsx3 (offline TTS)
    pyttsx3_rate: int = field(default_factory=lambda: _env_int("PYTTSX3_RATE", 150))
    pyttsx3_volume: float = field(default_factory=lambda: _env_float("PYTTSX3_VOLUME", 1.0))
    pyttsx3_voice_id: Optional[str] = field(default_factory=lambda: _env("PYTTSX3_VOICE_ID") or None)


# ===========================================
# Conversation Configuration
# ===========================================

@dataclass
class ConversationConfig:
    """Conversation flow and LLM settings."""
    
    # Language
    language: str = field(default_factory=lambda: _env("BOOTH_LANGUAGE", "ar"))
    default_locale: str = field(default_factory=lambda: _env("BOOTH_DEFAULT_LOCALE", "ar-SA"))
    
    # LLM Settings
    use_llm: bool = field(default_factory=lambda: _env_bool("BOOTH_USE_LLM", True))
    llm_provider: str = field(default_factory=lambda: _env("BOOTH_LLM_PROVIDER", "auto"))  # auto | openai | anthropic | fallback
    llm_model: str = field(default_factory=lambda: _env("BOOTH_LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = field(default_factory=lambda: _env_float("BOOTH_LLM_TEMPERATURE", 0.7))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("BOOTH_LLM_MAX_TOKENS", 200))
    
    # Anthropic/Claude specific
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-3-haiku-20240307"))
    
    # Conversation flow
    listen_timeout: int = field(default_factory=lambda: _env_int("BOOTH_LISTEN_TIMEOUT", 10))
    consent_attempts: int = field(default_factory=lambda: _env_int("BOOTH_CONSENT_ATTEMPTS", 4))
    max_errors: int = field(default_factory=lambda: _env_int("BOOTH_MAX_ERRORS", 3))
    max_conversation_turns: int = field(default_factory=lambda: _env_int("BOOTH_MAX_CONVERSATION_TURNS", 20))
    
    # Charity recommendations
    max_recommendations: int = field(default_factory=lambda: _env_int("BOOTH_MAX_RECOMMENDATIONS", 3))
    shuffle_recommendations: bool = field(default_factory=lambda: _env_bool("BOOTH_SHUFFLE_RECOMMENDATIONS", True))
    
    # Response customization
    greeting_style: str = field(default_factory=lambda: _env("BOOTH_GREETING_STYLE", "gulf"))  # gulf | formal | casual
    use_gender_greetings: bool = field(default_factory=lambda: _env_bool("BOOTH_USE_GENDER_GREETINGS", True))


# ===========================================
# Database Configuration
# ===========================================

@dataclass
class DatabaseConfig:
    """Database and file storage settings."""
    
    # SQLite database
    path: str = field(default_factory=lambda: _env("BOOTH_DB_PATH", "booth_data.db"))
    
    # JSON data files
    faces_path: str = field(default_factory=lambda: _env("BOOTH_FACES_PATH", "booth_known_faces.json"))
    charities_path: str = field(default_factory=lambda: _env("BOOTH_CHARITIES_PATH", "booth_charities.json"))
    
    # Encryption
    encryption_key: Optional[str] = field(default_factory=lambda: _env("BOOTH_DATA_KEY") or None)
    hmac_key: Optional[str] = field(default_factory=lambda: _env("BOOTH_DATA_HMAC_KEY") or None)
    require_hmac: bool = field(default_factory=lambda: _env_bool("BOOTH_DATA_REQUIRE_HMAC", False))
    
    # Phone storage
    store_phone: bool = field(default_factory=lambda: _env_bool("BOOTH_STORE_PHONE", True))
    encrypt_phone: bool = field(default_factory=lambda: _env_bool("BOOTH_ENCRYPT_PHONE", True))
    
    # Export settings
    export_path: str = field(default_factory=lambda: _env("BOOTH_EXPORT_PATH", "exports"))


# ===========================================
# Privacy Configuration (GDPR)
# ===========================================

@dataclass
class PrivacyConfig:
    """Privacy and GDPR compliance settings."""
    
    # Data retention
    retention_days: int = field(default_factory=lambda: _env_int("BOOTH_DATA_RETENTION_DAYS", 30))
    retention_action: str = field(default_factory=lambda: _env("BOOTH_RETENTION_ACTION", "anonymize"))  # anonymize | delete
    retention_warn_days: int = field(default_factory=lambda: _env_int("BOOTH_RETENTION_WARN_DAYS", 7))
    
    # Per-category retention (days)
    pii_retention_days: int = field(default_factory=lambda: _env_int("BOOTH_PII_RETENTION_DAYS", 30))
    face_retention_days: int = field(default_factory=lambda: _env_int("BOOTH_FACE_RETENTION_DAYS", 30))
    interaction_retention_days: int = field(default_factory=lambda: _env_int("BOOTH_INTERACTION_RETENTION_DAYS", 90))
    donation_retention_days: int = field(default_factory=lambda: _env_int("BOOTH_DONATION_RETENTION_DAYS", 2555))  # ~7 years
    
    # Retention exceptions
    keep_donors: bool = field(default_factory=lambda: _env_bool("BOOTH_KEEP_DONORS", True))
    keep_consented: bool = field(default_factory=lambda: _env_bool("BOOTH_KEEP_CONSENTED", False))
    
    # Consent
    require_consent: bool = field(default_factory=lambda: _env_bool("BOOTH_REQUIRE_CONSENT", True))
    consent_version: str = field(default_factory=lambda: _env("BOOTH_CONSENT_VERSION", "1.0"))
    
    # Consent text (can be customized)
    consent_text_ar: str = field(default_factory=lambda: _env(
        "BOOTH_CONSENT_TEXT_AR",
        "هل توافق على حفظ بياناتك للتواصل معك لاحقاً بخصوص المشاريع الخيرية؟"
    ))
    consent_text_en: str = field(default_factory=lambda: _env(
        "BOOTH_CONSENT_TEXT_EN",
        "Do you consent to storing your data for follow-up about charity projects?"
    ))
    
    # Anonymization
    anonymize_on_withdrawal: bool = field(default_factory=lambda: _env_bool("BOOTH_ANONYMIZE_ON_WITHDRAWAL", True))
    
    # Audit logging
    audit_enabled: bool = field(default_factory=lambda: _env_bool("BOOTH_AUDIT_ENABLED", True))
    audit_log_path: str = field(default_factory=lambda: _env("BOOTH_AUDIT_LOG", "booth_audit.log"))
    
    # Data portability
    enable_data_export: bool = field(default_factory=lambda: _env_bool("BOOTH_ENABLE_DATA_EXPORT", True))
    export_formats: List[str] = field(default_factory=lambda: _env_list("BOOTH_EXPORT_FORMATS", ["json", "csv"]))


# ===========================================
# Debug & Profiling Configuration
# ===========================================

@dataclass
class DebugConfig:
    """Debug and profiling settings."""
    
    debug: bool = field(default_factory=lambda: _env_bool("BOOTH_DEBUG", False))
    verbose: bool = field(default_factory=lambda: _env_bool("BOOTH_VERBOSE", False))
    
    # Profiling
    profile_enabled: bool = field(default_factory=lambda: _env_bool("BOOTH_PROFILE", False))
    profile_log_path: str = field(default_factory=lambda: _env("BOOTH_PROFILE_LOG", "booth_profile.log"))
    
    # Logging
    log_level: str = field(default_factory=lambda: _env("BOOTH_LOG_LEVEL", "INFO"))
    log_file: str = field(default_factory=lambda: _env("BOOTH_LOG_FILE", "booth.log"))
    log_format: str = field(default_factory=lambda: _env(
        "BOOTH_LOG_FORMAT",
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    
    # Testing
    mock_audio: bool = field(default_factory=lambda: _env_bool("BOOTH_MOCK_AUDIO", False))
    mock_camera: bool = field(default_factory=lambda: _env_bool("BOOTH_MOCK_CAMERA", False))


# ===========================================
# Main Application Configuration
# ===========================================

@dataclass
class AppConfig:
    """
    Main application configuration.
    Aggregates all configuration sections.
    """
    
    api: APIKeysConfig = field(default_factory=APIKeysConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    
    # Application info
    app_name: str = "Charity Booth Robot"
    app_version: str = "2.0.0"
    
    @classmethod
    def load(cls) -> "AppConfig":
        """Load configuration from environment variables."""
        return cls()
    
    def validate(self) -> List[str]:
        """
        Validate configuration and return list of warnings.
        Does not block execution, just reports issues.
        """
        warnings = []
        
        # API Key warnings
        if self.conversation.use_llm and not self.api.has_openai and not self.api.has_anthropic:
            warnings.append("LLM enabled but no API key (OPENAI_API_KEY or ANTHROPIC_API_KEY) configured")
        
        if self.audio.tts_provider == "elevenlabs" and not self.api.has_elevenlabs:
            warnings.append("ElevenLabs TTS selected but ELEVENLABS_API_KEY not set")
        
        if self.audio.tts_provider == "openai" and not self.api.has_openai:
            warnings.append("OpenAI TTS selected but OPENAI_API_KEY not set")
        
        if self.audio.stt_provider == "whisper" and not self.api.has_openai:
            warnings.append("Whisper STT selected but OPENAI_API_KEY not set")
        
        if self.audio.stt_provider == "assemblyai" and not self.api.has_assemblyai:
            warnings.append("AssemblyAI STT selected but ASSEMBLYAI_API_KEY not set")
        
        # Vosk model path
        if self.audio.stt_provider == "vosk":
            vosk_path = Path(self.audio.vosk_model_path)
            if not vosk_path.exists():
                warnings.append(f"Vosk model not found at: {self.audio.vosk_model_path}")
        
        # Database encryption
        if self.database.encrypt_phone and not self.database.encryption_key:
            warnings.append("Phone encryption enabled but BOOTH_DATA_KEY not set")
        
        # Privacy settings
        if self.privacy.retention_days < 7:
            warnings.append(f"Very short retention period: {self.privacy.retention_days} days")
        
        return warnings
    
    def print_summary(self) -> None:
        """Print configuration summary."""
        print("\n" + "=" * 60)
        print(f"🔧 {self.app_name} v{self.app_version} - Configuration")
        print("=" * 60)
        
        print("\n📡 API Providers:")
        print(f"   LLM:    {self.api.get_available_llm()}")
        print(f"   TTS:    {self.api.get_available_tts()}")
        print(f"   STT:    {self.api.get_available_stt()}")
        
        print("\n🎥 Camera:")
        print(f"   Device: {self.camera.index}")
        print(f"   Size:   {self.camera.frame_width}x{self.camera.frame_height}")
        
        print("\n🔊 Audio:")
        print(f"   TTS:    {self.audio.tts_provider}")
        print(f"   STT:    {self.audio.stt_provider}")
        print(f"   Voice:  {self.audio.edge_voice}")
        
        print("\n💬 Conversation:")
        print(f"   LLM:    {'Enabled' if self.conversation.use_llm else 'Disabled'}")
        print(f"   Model:  {self.conversation.llm_model}")
        print(f"   Lang:   {self.conversation.language}")
        
        print("\n🔒 Privacy:")
        print(f"   Retention: {self.privacy.retention_days} days")
        print(f"   Action:    {self.privacy.retention_action}")
        print(f"   Consent:   {'Required' if self.privacy.require_consent else 'Optional'}")
        
        # Show warnings
        warnings = self.validate()
        if warnings:
            print("\n⚠️  Warnings:")
            for w in warnings:
                print(f"   • {w}")
        
        print("\n" + "=" * 60 + "\n")
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary (for JSON export)."""
        return {
            "api": {
                "openai": self.api.has_openai,
                "anthropic": self.api.has_anthropic,
                "elevenlabs": self.api.has_elevenlabs,
                "assemblyai": self.api.has_assemblyai,
            },
            "camera": {
                "index": self.camera.index,
                "resolution": f"{self.camera.frame_width}x{self.camera.frame_height}",
                "face_tolerance": self.camera.face_tolerance,
            },
            "audio": {
                "tts_provider": self.audio.tts_provider,
                "stt_provider": self.audio.stt_provider,
                "sample_rate": self.audio.sample_rate,
                "language": self.audio.default_language,
            },
            "conversation": {
                "use_llm": self.conversation.use_llm,
                "model": self.conversation.llm_model,
                "language": self.conversation.language,
            },
            "privacy": {
                "retention_days": self.privacy.retention_days,
                "retention_action": self.privacy.retention_action,
                "require_consent": self.privacy.require_consent,
            },
            "debug": self.debug.debug,
        }


# ===========================================
# Global Configuration Instance
# ===========================================

CONFIG = AppConfig.load()


# ===========================================
# CLI for Config Testing
# ===========================================

if __name__ == "__main__":
    CONFIG.print_summary()
    
    print("📋 Full Configuration (dict):")
    import json
    print(json.dumps(CONFIG.to_dict(), indent=2))
