#!/usr/bin/env python3
"""
Interactive booth robot: camera face recognition, asks name & phone (with consent),
recommends charity projects, speaks Arabic, and recognizes different accents.
Main thread ONLY runs the camera loop so the window never freezes; TTS/STT run in a worker thread.
"""
import cv2
import os
import sys
import time
import threading
import face_recognition

from booth_config import (
    CAMERA_INDEX,
    CONSENT_ATTEMPTS,
    FACE_STABLE_SEC,
    FACE_TOLERANCE,
    FACE_WAIT_TIMEOUT_SEC,
    PROFILE_LOG_EVERY_N_FRAMES,
    STORE_PHONE,
)
from booth_data import add_face, find_face
from booth_profiler import PROFILER
from booth_tts import speak_arabic
from booth_stt import listen_yes_no, listen_until_silence, normalize_phone_number
from booth_conversation import (
    ConversationManager,
    ConversationPhase,
    Prompts,
)
from booth_charity import (
    CHARITY_DB,
    format_project_details_ar,
    format_multiple_recommendations_ar,
)

# --- Overlay Messages ---
OVERLAY_LOOK = "طالع الكاميرا"
OVERLAY_LISTENING = "أسمعك..."
OVERLAY_REGISTER = "قل نعم أو لا"
OVERLAY_CHARITY = "مشاريع خيرية"

TOLERANCE = FACE_TOLERANCE
WINDOW_NAME = "Booth - Robot"

# Shared state: main thread reads phase/message, writes face_encoding/face_found/consent_key; worker does the rest.
state = {
    "phase": "preview",       # preview | wait_face | register_consent | charity | done | quit
    "message": "Starting...",
    "listening": False,       # True while recording (show "Listening..." on screen)
    "consent_key": None,      # "y" or "n" when user presses Y/N during consent
    "face_encoding": None,
    "face_found": False,
    "gender": None,           # "male" | "female" | None
    "quit": False,
    "lock": threading.Lock(),
    "current_project": None,  # Currently displayed charity project
}


GENDER_MODEL_PROTO = os.path.join("models", "gender_deploy.prototxt")
GENDER_MODEL_WEIGHTS = os.path.join("models", "gender_net.caffemodel")
_gender_net = None
_gender_labels = ["male", "female"]


def _load_gender_model():
    global _gender_net
    if _gender_net is not None:
        return _gender_net
    if not (os.path.exists(GENDER_MODEL_PROTO) and os.path.exists(GENDER_MODEL_WEIGHTS)):
        return None
    try:
        _gender_net = cv2.dnn.readNetFromCaffe(GENDER_MODEL_PROTO, GENDER_MODEL_WEIGHTS)
    except Exception:
        _gender_net = None
    return _gender_net


def detect_gender(frame_bgr, face_box):
    """Return 'male'|'female' if model is available, else None."""
    net = _load_gender_model()
    if net is None or face_box is None:
        return None
    t, r, b, l = face_box
    h, w = frame_bgr.shape[:2]
    t = max(0, t)
    l = max(0, l)
    b = min(h, b)
    r = min(w, r)
    if b <= t or r <= l:
        return None
    face = frame_bgr[t:b, l:r]
    if face.size == 0:
        return None
    blob = cv2.dnn.blobFromImage(
        face,
        scalefactor=1.0,
        size=(227, 227),
        mean=(78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False,
        crop=False,
    )
    try:
        net.setInput(blob)
        preds = net.forward()
        idx = int(preds[0].argmax())
        return _gender_labels[idx] if idx in (0, 1) else None
    except Exception:
        return None


def get_best_face_encoding(frame_rgb):
    """One face encoding; downscale to 320px for speed."""
    h, w = frame_rgb.shape[:2]
    if max(h, w) > 320:
        scale = 320 / max(h, w)
        small = cv2.resize(frame_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        frame_rgb = small
    try:
        encodings = face_recognition.face_encodings(frame_rgb)
        boxes = face_recognition.face_locations(frame_rgb)
    except Exception:
        return None
    if not encodings or not boxes:
        return None
    if len(boxes) == 1:
        return encodings[0]
    areas = [(b[2] - b[0]) * (b[1] - b[3]) for b in boxes]
    idx = max(range(len(areas)), key=lambda i: areas[i])
    return encodings[idx]


# --- Wrapper functions for ConversationManager ---
def _speak_wrapper(text: str) -> None:
    """Speak and update UI state."""
    print(f"[Robot]: {text}")
    speak_arabic(text)


def _listen_yes_no_wrapper(timeout_sec: int, phrase_limit_sec: float) -> bool | None:
    """Listen for yes/no with UI state updates."""
    with state["lock"]:
        state["listening"] = True
    try:
        result = listen_yes_no(timeout_sec=timeout_sec, phrase_limit_sec=phrase_limit_sec)
        return result
    finally:
        with state["lock"]:
            state["listening"] = False


def _listen_wrapper(max_sec: int, silence_sec: float, language: str) -> str | None:
    """Listen for speech with UI state updates."""
    with state["lock"]:
        state["listening"] = True
    try:
        result = listen_until_silence(max_sec=max_sec, silence_sec=silence_sec, language=language)
        if result:
            print(f"[Heard]: {result}")
        return result
    finally:
        with state["lock"]:
            state["listening"] = False


def worker():
    """Runs the conversation flow: greeting, data collection, charity recommendations."""
    try:
        # Create conversation manager with our speech functions
        conv = ConversationManager(
            speak_func=_speak_wrapper,
            listen_yes_no_func=_listen_yes_no_wrapper,
            listen_func=_listen_wrapper,
        )

        # --- Phase 1: Wait for face ---
        with state["lock"]:
            state["phase"] = "wait_face"
            state["message"] = OVERLAY_LOOK
            state["face_found"] = False
            state["face_encoding"] = None
            state["gender"] = None

        print(f"[Robot]: {Prompts.LOOK_AT_CAMERA}")
        speak_arabic(Prompts.LOOK_AT_CAMERA)
        time.sleep(0.4)

        deadline = time.time() + FACE_WAIT_TIMEOUT_SEC
        encoding = None
        while time.time() < deadline:
            with state["lock"]:
                if state["face_found"] and state["face_encoding"] is not None:
                    encoding = state["face_encoding"]
                    break
                if state["quit"]:
                    return
            time.sleep(0.2)
        else:
            speak_arabic(Prompts.FACE_NOT_FOUND)
            with state["lock"]:
                state["phase"] = "done"
                state["quit"] = True
            return

        # --- Phase 2: Check if known face ---
        with state["lock"]:
            gender = state.get("gender")

        conv.set_face_data(encoding, gender)

        name, phone = find_face(encoding, tolerance=TOLERANCE)
        if name:
            conv.set_returning_visitor(name, phone or "")

        # --- Phase 3: Start conversation flow ---
        conv.set_phase(ConversationPhase.GREETING)

        with state["lock"]:
            state["phase"] = "conversation"
            state["message"] = "مرحبا"

        # Run greeting
        conv.do_greeting()

        # If new visitor, handle consent and data collection
        if not conv.state.visitor.is_returning:
            # Consent phase
            with state["lock"]:
                state["phase"] = "register_consent"
                state["message"] = OVERLAY_REGISTER

            consent_result = None
            for attempt in range(CONSENT_ATTEMPTS):
                # Check for keyboard consent
                with state["lock"]:
                    key = state.get("consent_key")
                    state["consent_key"] = None
                if key == "y":
                    conv.state.visitor.gave_consent = True
                    conv.set_phase(ConversationPhase.COLLECT_NAME)
                    consent_result = True
                    break
                if key == "n":
                    _speak_wrapper(Prompts.CONSENT_DECLINED)
                    conv.set_phase(ConversationPhase.CHARITY_INTRO)
                    consent_result = False
                    break

                # Voice consent
                consent_result = conv.do_ask_consent()
                if consent_result is not None:
                    break

            # If consent given, collect data
            if conv.state.visitor.gave_consent:
                # Collect name
                while conv.get_phase() == ConversationPhase.COLLECT_NAME:
                    with state["lock"]:
                        if state["quit"]:
                            return
                    conv.do_collect_name()

                # Collect phone
                if STORE_PHONE:
                    while conv.get_phase() == ConversationPhase.COLLECT_PHONE:
                        with state["lock"]:
                            if state["quit"]:
                                return
                        conv.do_collect_phone()
                else:
                    conv.state.visitor.phone = "—"
                    conv.set_phase(ConversationPhase.SAVING_DATA)

                # Save face data
                if conv.get_phase() == ConversationPhase.SAVING_DATA:
                    phone_text = normalize_phone_number(conv.state.visitor.phone) or conv.state.visitor.phone
                    add_face(
                        encoding,
                        conv.state.visitor.name,
                        phone_text if STORE_PHONE else None
                    )
                    conv.do_saving_complete()

        # --- Phase 4: Charity recommendations ---
        with state["lock"]:
            state["phase"] = "charity"
            state["message"] = OVERLAY_CHARITY

        # Charity intro
        if conv.get_phase() == ConversationPhase.CHARITY_INTRO:
            conv.do_charity_intro()

        # Ask about interests
        while conv.get_phase() == ConversationPhase.ASK_INTEREST:
            with state["lock"]:
                if state["quit"]:
                    return
            conv.do_ask_interest()

        # Present recommendations
        if conv.get_phase() == ConversationPhase.PRESENTING_RECOMMENDATIONS:
            with state["lock"]:
                if conv.state.visitor.recommended_projects:
                    state["current_project"] = conv.state.visitor.recommended_projects[0]
            conv.do_present_recommendations()

        # Handle more info requests
        if conv.get_phase() == ConversationPhase.ASK_MORE_INFO:
            conv.do_ask_more_info()

        # Show project details if requested
        if conv.get_phase() == ConversationPhase.PROJECT_DETAILS:
            with state["lock"]:
                state["current_project"] = conv.state.visitor.selected_project
            conv.do_project_details()

        # --- Phase 5: Farewell ---
        conv.do_farewell()

        with state["lock"]:
            state["phase"] = "done"
            state["quit"] = True

    except Exception as e:
        print(f"[Worker error]: {e}")
        import traceback
        traceback.print_exc()
        with state["lock"]:
            state["quit"] = True


def draw_overlay(frame, phase, msg, listening, current_project):
    """Draw UI overlay on the camera frame."""
    h, w = frame.shape[:2]

    # Semi-transparent header background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Main message
    cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Listening indicator
    if listening:
        cv2.putText(frame, OVERLAY_LISTENING, (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Charity project info (if in charity phase)
    if phase == "charity" and current_project:
        # Draw project info box at bottom
        box_h = 80
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - box_h), (w, h), (40, 40, 40), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

        # Project name (can't render Arabic properly in OpenCV, so show English or placeholder)
        project_text = f"Project: {current_project.name_en[:40]}"
        progress_text = f"Progress: {int(current_project.progress_percent)}%"

        cv2.putText(frame, project_text, (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, progress_text, (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

        # Progress bar
        bar_x = w - 220
        bar_w = 200
        bar_h = 20
        bar_y = h - 45
        progress = min(1.0, current_project.progress_percent / 100.0)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 200, 0), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 1)

    # Footer with controls
    cv2.putText(frame, "Y=Yes N=No Q=Quit", (20, h - 10 if not current_project else h - 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

    return frame


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # Lower resolution = faster frames
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        cv2.startWindowThread()
    except Exception:
        pass

    with state["lock"]:
        state["phase"] = "preview"
        state["message"] = OVERLAY_LOOK
        state["listening"] = False
        state["consent_key"] = None
        state["quit"] = False
        state["face_found"] = False
        state["face_encoding"] = None
        state["gender"] = None
        state["current_project"] = None

    PROFILER.log("booth.start", camera_index=CAMERA_INDEX)
    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    print("=" * 50)
    print("Interactive Charity Booth Robot")
    print("=" * 50)
    print("Camera window runs in main thread (won't freeze).")
    print("Press Y=Yes, N=No, Q=Quit")
    print("=" * 50)

    last_encoding = None
    stable_since = None
    STABLE_SEC = FACE_STABLE_SEC
    frame_skip = 0
    frame_count = 0
    fps_window_start = time.perf_counter()

    while True:
        with state["lock"]:
            if state["quit"]:
                break
            phase = state["phase"]
            msg = state["message"]
            listening = state.get("listening", False)
            current_project = state.get("current_project")

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if PROFILER.enabled and frame_count % PROFILE_LOG_EVERY_N_FRAMES == 0:
            now = time.perf_counter()
            elapsed = now - fps_window_start
            if elapsed > 0:
                fps = frame_count / elapsed
                PROFILER.log("camera.fps", fps=round(fps, 2), frames=frame_count, elapsed_s=round(elapsed, 2))
            frame_count = 0
            fps_window_start = now

        # Face detection phase
        if phase == "wait_face":
            frame_skip += 1
            if frame_skip % 6 == 0:
                enc_start = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    enc = get_best_face_encoding(rgb)
                except Exception:
                    enc = None

                if PROFILER.enabled:
                    enc_ms = (time.perf_counter() - enc_start) * 1000.0
                    PROFILER.log("face.encode", duration_ms=round(enc_ms, 2), found=enc is not None)

                if enc is not None:
                    if last_encoding is None:
                        last_encoding = enc
                        stable_since = time.time()
                    else:
                        try:
                            dist = face_recognition.face_distance([last_encoding], enc)[0]
                        except Exception:
                            dist = 1.0
                        if dist > 0.4:
                            last_encoding = enc
                            stable_since = time.time()
                        elif stable_since and (time.time() - stable_since) >= STABLE_SEC:
                            try:
                                boxes = face_recognition.face_locations(rgb)
                                if boxes:
                                    t, r, b, l = boxes[0]
                                    cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                                    cv2.putText(frame, "Face OK", (l, t - 10),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            except Exception:
                                boxes = None
                            gender = detect_gender(frame, boxes[0] if boxes else None)
                            with state["lock"]:
                                state["face_encoding"] = enc
                                state["face_found"] = True
                                state["gender"] = gender
                            last_encoding = None
                            stable_since = None
                else:
                    last_encoding = None
                    stable_since = None

        # Draw UI overlay
        frame = draw_overlay(frame, phase, msg, listening, current_project)

        try:
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                with state["lock"]:
                    state["quit"] = True
                break

            if phase == "register_consent":
                if key == ord("y") or key == ord("Y"):
                    with state["lock"]:
                        state["consent_key"] = "y"
                elif key == ord("n") or key == ord("N"):
                    with state["lock"]:
                        state["consent_key"] = "n"
        except Exception:
            break

    cap.release()
    cv2.destroyAllWindows()
    worker_thread.join(timeout=1.0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nBooth error: {e}")
        import traceback
        traceback.print_exc()
