"""
Face + contact storage for the booth.
Stores face encodings with name and phone; consent is assumed to be taken before use.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import pickle
import tempfile
import warnings
import numpy as np
import face_recognition

from booth_config import (
    DATA_ENCRYPTION_KEY,
    DATA_HMAC_KEY,
    DATA_PATH,
    DATA_REQUIRE_HMAC,
    LEGACY_DATA_PATH,
    STORE_PHONE,
)

try:
    from cryptography.fernet import Fernet, InvalidToken

    _HAS_FERNET = True
except Exception:
    _HAS_FERNET = False


def _get_fernet() -> Fernet | None:
    if not DATA_ENCRYPTION_KEY:
        return None
    if not _HAS_FERNET:
        warnings.warn("DATA_ENCRYPTION_KEY set but cryptography is not installed.", UserWarning)
        return None
    try:
        key = DATA_ENCRYPTION_KEY.encode("utf-8")
        return Fernet(key)
    except Exception:
        warnings.warn("Invalid DATA_ENCRYPTION_KEY.", UserWarning)
        return None


def _compute_hmac(payload: bytes) -> str | None:
    if not DATA_HMAC_KEY:
        return None
    key = DATA_HMAC_KEY.encode("utf-8")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def _verify_hmac(payload: bytes, expected: str | None) -> bool:
    if not DATA_HMAC_KEY:
        return expected is None
    if not expected:
        return False
    actual = _compute_hmac(payload)
    return hmac.compare_digest(actual or "", expected)


def _atomic_write(path: str, content: str) -> None:
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".booth_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, path)
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass


def _entries_to_payload(entries) -> bytes:
    to_save = []
    for e in entries:
        enc = e["encoding"]
        to_save.append({
            "encoding": enc.tolist() if hasattr(enc, "tolist") else enc,
            "name": e["name"],
            "phone": e["phone"],
        })
    return json.dumps(to_save, ensure_ascii=True).encode("utf-8")


def _payload_to_entries(payload: bytes):
    data = json.loads(payload.decode("utf-8"))
    for entry in data:
        if isinstance(entry.get("encoding"), list):
            entry["encoding"] = np.array(entry["encoding"])
    return data


def _load_legacy_pkl():
    if not os.path.exists(LEGACY_DATA_PATH):
        return []
    try:
        with open(LEGACY_DATA_PATH, "rb") as f:
            data = pickle.load(f)
        for entry in data:
            if isinstance(entry["encoding"], list):
                entry["encoding"] = np.array(entry["encoding"])
        return data
    except Exception:
        warnings.warn("Failed to load legacy pickle data.", UserWarning)
        return []


def load_known_faces():
    """Load list of {encoding, name, phone} from disk."""
    if not os.path.exists(DATA_PATH):
        legacy = _load_legacy_pkl()
        if legacy:
            save_known_faces(legacy)
        return legacy

    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
    except Exception:
        warnings.warn("Failed to load booth data JSON; attempting legacy format.", UserWarning)
        legacy = _load_legacy_pkl()
        if legacy:
            save_known_faces(legacy)
        return legacy

    if isinstance(wrapper, list):
        payload = json.dumps(wrapper, ensure_ascii=True).encode("utf-8")
        return _payload_to_entries(payload)

    payload_b64 = wrapper.get("payload")
    if not payload_b64:
        return []
    try:
        payload = base64.b64decode(payload_b64.encode("ascii"))
    except Exception:
        return []

    if not _verify_hmac(payload, wrapper.get("hmac")):
        if DATA_REQUIRE_HMAC or DATA_HMAC_KEY:
            warnings.warn("Data HMAC verification failed; ignoring data file.", UserWarning)
            return []

    if wrapper.get("enc"):
        fernet = _get_fernet()
        if not fernet:
            warnings.warn("Encrypted data present but no valid key; ignoring data.", UserWarning)
            return []
        try:
            payload = fernet.decrypt(payload)
        except InvalidToken:
            warnings.warn("Failed to decrypt booth data.", UserWarning)
            return []

    try:
        return _payload_to_entries(payload)
    except Exception:
        warnings.warn("Failed to parse booth data.", UserWarning)
        return []


def save_known_faces(entries):
    """Save list of {encoding, name, phone}. Encodings stored as lists for compatibility."""
    payload = _entries_to_payload(entries)
    fernet = _get_fernet()
    encrypted = False
    if fernet:
        payload = fernet.encrypt(payload)
        encrypted = True
    hmac_hex = _compute_hmac(payload)
    wrapper = {
        "v": 1,
        "enc": encrypted,
        "payload": base64.b64encode(payload).decode("ascii"),
        "hmac": hmac_hex,
    }
    _atomic_write(DATA_PATH, json.dumps(wrapper, ensure_ascii=True))


def add_face(encoding, name, phone):
    """Append one face and save."""
    entries = load_known_faces()
    enc = encoding
    if hasattr(enc, "tolist"):
        enc = enc.tolist()
    entries.append({
        "encoding": np.array(enc) if isinstance(enc, list) else enc,
        "name": name,
        "phone": phone if STORE_PHONE else None,
    })
    save_known_faces(entries)


def find_face(encoding, tolerance=0.55):
    """Return (name, phone) if match found, else (None, None)."""
    entries = load_known_faces()
    if not entries:
        return None, None
    encodings = np.array([e["encoding"] for e in entries])
    distances = face_recognition.face_distance(encodings, encoding)
    idx = np.argmin(distances)
    if distances[idx] <= tolerance:
        return entries[idx]["name"], entries[idx].get("phone")
    return None, None
