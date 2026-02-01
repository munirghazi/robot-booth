"""
Audio Optimization Module for the Interactive Charity Booth Robot.

Provides:
- TTS caching for common phrases
- Audio preloading and warm-up
- Async speech synthesis
- Low-latency playback
- Conversation flow speed optimizations
"""
from __future__ import annotations

import os
import time
import hashlib
import threading
import queue
from pathlib import Path
from typing import Optional, Dict, Callable, List
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from config import CONFIG


# ===========================================
# TTS Cache for Common Phrases
# ===========================================

class TTSCache:
    """
    Caches synthesized audio files for common phrases.
    Dramatically reduces latency for repeated phrases.
    """
    
    def __init__(self, cache_dir: str = "audio_cache", max_size_mb: int = 100):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self._cache_index: Dict[str, str] = {}  # hash -> file path
        self._load_index()
    
    def _get_hash(self, text: str, voice: str = "") -> str:
        """Generate unique hash for text+voice combination."""
        key = f"{text}:{voice}"
        return hashlib.md5(key.encode()).hexdigest()[:16]
    
    def _load_index(self) -> None:
        """Load cache index from disk."""
        index_file = self.cache_dir / "index.txt"
        if index_file.exists():
            try:
                for line in index_file.read_text().splitlines():
                    if ":" in line:
                        hash_key, path = line.split(":", 1)
                        if (self.cache_dir / path).exists():
                            self._cache_index[hash_key] = path
            except Exception:
                pass
    
    def _save_index(self) -> None:
        """Save cache index to disk."""
        index_file = self.cache_dir / "index.txt"
        try:
            lines = [f"{h}:{p}" for h, p in self._cache_index.items()]
            index_file.write_text("\n".join(lines))
        except Exception:
            pass
    
    def get(self, text: str, voice: str = "") -> Optional[str]:
        """
        Get cached audio file path for text.
        Returns None if not cached.
        """
        hash_key = self._get_hash(text, voice)
        if hash_key in self._cache_index:
            path = self.cache_dir / self._cache_index[hash_key]
            if path.exists():
                return str(path)
            else:
                del self._cache_index[hash_key]
        return None
    
    def put(self, text: str, voice: str, audio_path: str) -> str:
        """
        Store audio file in cache.
        Returns path to cached file.
        """
        hash_key = self._get_hash(text, voice)
        ext = Path(audio_path).suffix
        cached_path = f"{hash_key}{ext}"
        
        try:
            # Copy to cache
            import shutil
            dest = self.cache_dir / cached_path
            shutil.copy2(audio_path, dest)
            
            self._cache_index[hash_key] = cached_path
            self._save_index()
            
            return str(dest)
        except Exception:
            return audio_path
    
    def has(self, text: str, voice: str = "") -> bool:
        """Check if text is cached."""
        return self.get(text, voice) is not None
    
    def clear(self) -> int:
        """Clear cache. Returns number of files removed."""
        count = 0
        for path in self._cache_index.values():
            try:
                (self.cache_dir / path).unlink()
                count += 1
            except Exception:
                pass
        self._cache_index.clear()
        self._save_index()
        return count
    
    def get_size(self) -> int:
        """Get total cache size in bytes."""
        total = 0
        for path in self._cache_index.values():
            try:
                total += (self.cache_dir / path).stat().st_size
            except Exception:
                pass
        return total
    
    def cleanup_old(self, max_age_days: int = 7) -> int:
        """Remove files older than max_age_days."""
        count = 0
        cutoff = time.time() - (max_age_days * 86400)
        
        to_remove = []
        for hash_key, path in self._cache_index.items():
            try:
                full_path = self.cache_dir / path
                if full_path.stat().st_mtime < cutoff:
                    to_remove.append(hash_key)
                    full_path.unlink()
                    count += 1
            except Exception:
                pass
        
        for key in to_remove:
            del self._cache_index[key]
        
        self._save_index()
        return count


# Common Arabic phrases to pre-cache
COMMON_PHRASES = [
    "مرحباً",
    "أهلاً وسهلاً",
    "يا هلا والله! نورت الكشك.",
    "قبل ما نبدأ، وش اسمك الكريم؟",
    "عفواً ما سمعت زين. ممكن تعيد؟",
    "تمام، سجلت البيانات.",
    "لو ما عليك أمر، وش رقم جوالك؟",
    "ما في مشكلة، نكمل بدون رقم.",
    "وش المجال اللي يهمك أكثر؟",
    "لقيت لك مشاريع تناسب اهتمامك.",
    "تبي تساهم في هذا المشروع؟",
    "شكراً لزيارتك! جزاك الله خير.",
    "نعم",
    "لا",
    "صح",
    "غلط",
]


# ===========================================
# Async Speech Queue
# ===========================================

class AsyncSpeechQueue:
    """
    Queues speech synthesis requests for background processing.
    Reduces perceived latency by preparing speech in advance.
    """
    
    def __init__(self, tts_func: Callable[[str, Optional[str]], Optional[str]], max_workers: int = 2):
        self.tts_func = tts_func
        self.cache = TTSCache()
        self._queue: queue.Queue = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._preload_cache: Dict[str, str] = {}  # text -> audio_path
        self._running = True
        
        # Start background worker
        self._worker_thread = threading.Thread(target=self._process_queue, daemon=True)
        self._worker_thread.start()
    
    def _process_queue(self) -> None:
        """Background worker to process synthesis requests."""
        while self._running:
            try:
                text, voice, callback = self._queue.get(timeout=0.5)
                
                # Check cache first
                cached = self.cache.get(text, voice or "")
                if cached:
                    if callback:
                        callback(cached)
                    continue
                
                # Synthesize
                audio_path = self.tts_func(text, voice)
                if audio_path:
                    # Cache result
                    cached_path = self.cache.put(text, voice or "", audio_path)
                    if callback:
                        callback(cached_path)
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[AsyncSpeech] Error: {e}")
    
    def synthesize_async(
        self,
        text: str,
        voice: Optional[str] = None,
        callback: Callable[[str], None] = None
    ) -> None:
        """Queue text for async synthesis."""
        self._queue.put((text, voice, callback))
    
    def preload(self, texts: List[str], voice: Optional[str] = None) -> None:
        """Preload common phrases into cache."""
        for text in texts:
            if not self.cache.has(text, voice or ""):
                self.synthesize_async(text, voice)
    
    def get_cached(self, text: str, voice: Optional[str] = None) -> Optional[str]:
        """Get cached audio path if available."""
        return self.cache.get(text, voice or "")
    
    def stop(self) -> None:
        """Stop the async worker."""
        self._running = False
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2)


# ===========================================
# Optimized Audio Handler Wrapper
# ===========================================

class OptimizedAudioHandler:
    """
    Wrapper around AudioHandler with optimizations:
    - TTS caching
    - Preloading common phrases
    - Async synthesis
    - Reduced latency settings
    """
    
    def __init__(self, base_handler=None):
        self._base = base_handler
        self._cache = TTSCache()
        self._async_queue: Optional[AsyncSpeechQueue] = None
        self._warm = False
        
        # Latency tracking
        self._speak_times: List[float] = []
        self._listen_times: List[float] = []
    
    def _ensure_base(self):
        """Lazy-load base handler."""
        if self._base is None:
            from audio_handler import AudioHandler
            self._base = AudioHandler()
        return self._base
    
    def warm_up(self) -> None:
        """
        Warm up the audio system:
        - Initialize audio devices
        - Preload common phrases
        - Calibrate noise levels
        """
        if self._warm:
            return
        
        print("[OptimizedAudio] Warming up...")
        start = time.time()
        
        handler = self._ensure_base()
        
        # Initialize async queue
        if handler.tts_provider:
            self._async_queue = AsyncSpeechQueue(
                tts_func=lambda t, v: handler.tts_provider.synthesize(t, v)
            )
            # Preload common phrases
            self._async_queue.preload(COMMON_PHRASES[:5])  # First 5 most important
        
        # Calibrate microphone if available
        try:
            handler.get_ambient_noise()
        except Exception:
            pass
        
        self._warm = True
        print(f"[OptimizedAudio] Warm-up complete ({time.time() - start:.2f}s)")
    
    def speak(
        self,
        text: str,
        voice: Optional[str] = None,
        blocking: bool = True
    ) -> bool:
        """
        Optimized speak with caching.
        """
        start = time.time()
        
        handler = self._ensure_base()
        
        # Check cache first
        cached_path = self._cache.get(text, voice or "")
        if cached_path:
            result = handler.player.play(cached_path, blocking=blocking, delete_after=False)
            self._speak_times.append(time.time() - start)
            return result
        
        # Synthesize and cache
        if handler.tts_provider:
            audio_path = handler.tts_provider.synthesize(text, voice)
            if audio_path:
                # Cache for next time
                self._cache.put(text, voice or "", audio_path)
                result = handler.player.play(audio_path, blocking=blocking, delete_after=True)
                self._speak_times.append(time.time() - start)
                return result
        
        return False
    
    def speak_async(
        self,
        text: str,
        voice: Optional[str] = None,
        on_ready: Callable[[str], None] = None
    ) -> None:
        """
        Synthesize speech asynchronously.
        Calls on_ready when audio file is ready.
        """
        if self._async_queue:
            self._async_queue.synthesize_async(text, voice, on_ready)
        else:
            # Fallback to sync
            handler = self._ensure_base()
            if handler.tts_provider:
                path = handler.tts_provider.synthesize(text, voice)
                if path and on_ready:
                    on_ready(path)
    
    def listen(
        self,
        timeout_sec: Optional[int] = None,
        phrase_limit_sec: Optional[float] = None,
        language: Optional[str] = None
    ) -> Optional[str]:
        """
        Optimized listen with faster response.
        """
        start = time.time()
        
        handler = self._ensure_base()
        
        # Use shorter silence duration for faster response
        silence_sec = min(phrase_limit_sec or 2.0, 1.5)
        
        result = handler.listen(
            max_sec=timeout_sec or 10,
            silence_sec=silence_sec,
            language=language or "ar"
        )
        
        self._listen_times.append(time.time() - start)
        return result
    
    def listen_yes_no(
        self,
        timeout_sec: int = 6,  # Shorter timeout for yes/no
        phrase_limit_sec: float = 1.5  # Shorter phrase limit
    ) -> Optional[bool]:
        """
        Optimized yes/no listening with faster detection.
        """
        handler = self._ensure_base()
        return handler.listen_yes_no(timeout_sec, "ar")
    
    def preload_phrases(self, phrases: List[str], voice: Optional[str] = None) -> None:
        """Preload phrases for faster playback later."""
        if self._async_queue:
            self._async_queue.preload(phrases, voice)
    
    def get_latency_stats(self) -> Dict[str, float]:
        """Get average latency statistics."""
        return {
            "avg_speak_ms": (sum(self._speak_times) / len(self._speak_times) * 1000) if self._speak_times else 0,
            "avg_listen_ms": (sum(self._listen_times) / len(self._listen_times) * 1000) if self._listen_times else 0,
            "cache_size_kb": self._cache.get_size() / 1024,
            "cache_hits": len([t for t in self._speak_times if t < 0.5]),  # Estimate
        }
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        if self._async_queue:
            self._async_queue.stop()


# ===========================================
# Conversation Flow Optimizations
# ===========================================

@dataclass
class ConversationTiming:
    """Timing settings for conversation flow."""
    
    # Speaking
    speak_delay_ms: int = 100          # Delay before speaking
    between_sentences_ms: int = 300     # Pause between sentences
    
    # Listening
    listen_timeout_sec: float = 8.0     # Max wait for response
    silence_threshold_sec: float = 1.5  # Silence to end recording
    yes_no_timeout_sec: float = 5.0     # Timeout for yes/no
    
    # Retries
    max_retries: int = 2                # Reduced from 3
    retry_delay_ms: int = 200           # Delay before retry
    
    # Transitions
    state_transition_ms: int = 100      # Delay between states
    
    @classmethod
    def fast(cls) -> "ConversationTiming":
        """Fast conversation settings (less pauses)."""
        return cls(
            speak_delay_ms=50,
            between_sentences_ms=200,
            listen_timeout_sec=6.0,
            silence_threshold_sec=1.0,
            yes_no_timeout_sec=4.0,
            max_retries=2,
            retry_delay_ms=100,
            state_transition_ms=50
        )
    
    @classmethod
    def normal(cls) -> "ConversationTiming":
        """Normal conversation settings."""
        return cls()
    
    @classmethod
    def slow(cls) -> "ConversationTiming":
        """Slow conversation settings (more pauses for accessibility)."""
        return cls(
            speak_delay_ms=200,
            between_sentences_ms=500,
            listen_timeout_sec=12.0,
            silence_threshold_sec=2.5,
            yes_no_timeout_sec=8.0,
            max_retries=3,
            retry_delay_ms=500,
            state_transition_ms=200
        )


def optimize_conversation_manager(manager, timing: ConversationTiming = None) -> None:
    """
    Apply timing optimizations to a ConversationManager.
    """
    timing = timing or ConversationTiming.fast()
    
    # Update session max errors
    if hasattr(manager, 'session') and manager.session:
        manager.session.max_errors = timing.max_retries
    
    # Store timing for reference
    manager._timing = timing


# ===========================================
# Quick Test
# ===========================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Audio Optimizations Test")
    print("=" * 60)
    
    # Test cache
    cache = TTSCache()
    print(f"\nCache directory: {cache.cache_dir}")
    print(f"Cache size: {cache.get_size() / 1024:.1f} KB")
    print(f"Cached items: {len(cache._cache_index)}")
    
    # Test timing
    fast = ConversationTiming.fast()
    print(f"\nFast timing:")
    print(f"  Listen timeout: {fast.listen_timeout_sec}s")
    print(f"  Silence threshold: {fast.silence_threshold_sec}s")
    print(f"  Max retries: {fast.max_retries}")
    
    print("\n" + "=" * 60)
