#!/usr/bin/env python3
"""
Quick healthcheck for camera, mic, STT, TTS, and data path.
Intended for operators before a demo or deployment.
"""
from __future__ import annotations

import os
import sys
import time
import tempfile

import cv2

from booth_config import DATA_PATH
from booth_tts import speak_arabic


def check_camera() -> bool:
    print("[CHECK] Camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  FAIL: Cannot open camera.")
        return False
    ok, _ = cap.read()
    cap.release()
    if not ok:
        print("  FAIL: Camera opened but could not read frame.")
        return False
    print("  OK: Camera opened and frame read.")
    return True


def check_mic() -> bool:
    print("[CHECK] Microphone (record 1s)...")
    try:
        from booth_stt import listen_for_speech
        _ = listen_for_speech(timeout_sec=1, phrase_limit_sec=1)
        print("  OK: Microphone record completed.")
        return True
    except Exception as exc:
        print(f"  FAIL: Microphone check error: {exc}")
        return False


def check_stt() -> bool:
    print("[CHECK] STT (say a short phrase)...")
    try:
        from booth_stt import listen_for_speech
        text = listen_for_speech(timeout_sec=7, phrase_limit_sec=4, language="ar-EG")
        if text:
            print(f"  OK: STT heard: {text!r}")
            return True
        print("  WARN: STT did not recognize speech.")
        return False
    except Exception as exc:
        print(f"  FAIL: STT error: {exc}")
        return False


def check_tts() -> bool:
    print("[CHECK] TTS (play test audio)...")
    try:
        speak_arabic("Test audio")
        print("  OK: TTS played.")
        return True
    except Exception as exc:
        print(f"  FAIL: TTS error: {exc}")
        return False


def check_data_path() -> bool:
    print("[CHECK] Data path write access...")
    path = os.path.dirname(DATA_PATH) or "."
    try:
        with tempfile.NamedTemporaryFile(prefix=".booth_check_", dir=path, delete=True) as _:
            pass
        print(f"  OK: Writable directory for {DATA_PATH!r}")
        return True
    except Exception as exc:
        print(f"  FAIL: Cannot write to {path!r}: {exc}")
        return False


def _setdefault_env(key: str, value: str) -> None:
    if key not in os.environ:
        os.environ[key] = value


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    # Apply STT tuning defaults for this healthcheck run.
    _setdefault_env("BOOTH_STT_LANGS", "ar-EG,ar-SA,ar-AE")
    _setdefault_env("BOOTH_STT_SHOW_ALL", "1")
    _setdefault_env("BOOTH_STT_DEBUG", "1")
    _setdefault_env("BOOTH_STT_RETRIES", "2")
    _setdefault_env("BOOTH_STT_RETRY_PHRASE_MULT", "1.8")
    _setdefault_env("BOOTH_STT_MAX_PHRASE_SEC", "12")

    print("Booth healthcheck starting...\n")
    results = [
        check_camera(),
        check_mic(),
        check_stt(),
        check_tts(),
        check_data_path(),
    ]
    print("\nBooth healthcheck complete.")
    if all(results):
        print("STATUS: OK")
        return 0
    if any(results):
        print("STATUS: PARTIAL")
        return 2
    print("STATUS: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
