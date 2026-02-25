# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

Interactive Charity Booth Robot — a Python 3.12 application with Arabic TTS/STT, face recognition, and charity recommendation. Single-service monolith using SQLite (embedded). See `README_BOOTH.md` for full docs.

### Running the application

- **Web UI (Streamlit):** `python3 -m streamlit run web_app.py --server.port 8501 --server.headless true`
- **Demo mode (no hardware):** `python3 main.py --demo` — text-based, no camera/audio required
- **Healthcheck:** `python3 main.py --healthcheck`
- **Stats:** `python3 main.py --stats`
- **Full booth (requires camera + mic):** `python3 main.py`

### Key gotchas

- **dlib build requires GCC, not Clang.** The default system compiler (`cc`/`c++`) links to Clang 18 which fails to find C++ standard library headers when building `dlib`. You must set `CC=gcc CXX=g++` before `pip install`. These are persisted in `~/.bashrc`.
- **`python3.12-dev` is required** for dlib/pybind11 compilation (`/usr/include/python3.12` must exist).
- **`libstdc++.so` symlink** may be needed: `sudo ln -sf /usr/lib/gcc/x86_64-linux-gnu/13/libstdc++.so /usr/lib/x86_64-linux-gnu/libstdc++.so`.
- **System audio/SDL libraries** (`libportaudio2`, `portaudio19-dev`, `libasound2-dev`, `libsdl2-mixer-2.0-0`) must be installed for `sounddevice` and `pygame`.
- **PyQt6 GUI requires additional system libraries**: `libegl1`, `libxkbcommon0`, `libxcb-cursor0`, `libxcb-icccm4`, `libxcb-keysyms1`, `libxcb-shape0`, `libxkbcommon-x11-0`, `libxcb-xkb1`. Without these, the xcb platform plugin fails to load.
- **OpenCV Qt plugin conflict**: The `opencv-python` package bundles its own Qt plugins that conflict with PyQt6. Use `opencv-python-headless` instead when running the PyQt6 GUI (`python3 main.py --gui`).
- **No camera/microphone** in cloud VMs — use `--demo`, `--no-camera`, `--no-audio` flags, or the Streamlit web interface (`web_app.py`).
- **API keys are optional.** All external APIs (OpenAI, Anthropic, ElevenLabs, AssemblyAI) fall back to free alternatives. See `env.example` for all config options; copy to `.env`.
- **`--list-charities` CLI command** has a pre-existing import bug (`Categories` vs `Category`); use `python3 -c "from charity_recommender import CHARITY_RECOMMENDER; ..."` directly or the Streamlit web UI to verify charity data.

### Testing

No automated test suite exists in this repo. Verify functionality with:
1. `python3 main.py --healthcheck` — checks all dependencies and hardware
2. `python3 main.py --stats` — verifies SQLite database connectivity
3. `python3 -m streamlit run web_app.py --server.headless true` — full web UI test
