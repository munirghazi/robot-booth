# Interactive Charity Booth Robot

Arabic-speaking interactive booth with camera face recognition that welcomes visitors, collects their information (with consent), and recommends charity projects based on their interests.

## Features

- **Consent first**: Speaks Arabic and asks for consent before using the camera or storing data.
- **Face recognition**: Uses the camera to recognize returning visitors or register new ones.
- **Name & phone collection**: Collects visitor information with proper consent handling.
- **Charity recommendations**: Intelligent recommendation engine that matches visitor interests to charity projects.
- **Arabic speech**: Full Arabic TTS and STT with support for multiple accents (Gulf, Egyptian, Levantine).
- **Modular architecture**: Clean separation between conversation logic, charity database, and main application.

## Project Structure

| File | Role |
|------|------|
| `main.py` | Entry point with CLI options (healthcheck, demo, list charities) |
| `booth_robot.py` | Main application: camera loop, face detection, conversation driver |
| `booth_conversation.py` | Conversation flow state machine and prompts |
| `booth_charity.py` | Charity database and recommendation engine |
| `booth_data.py` | Face encoding storage with encryption support |
| `booth_tts.py` | Arabic text-to-speech (edge-tts or ElevenLabs) |
| `booth_stt.py` | Speech-to-text with accent-robust Arabic recognition |
| `booth_config.py` | Centralized configuration via environment variables |
| `booth_profiler.py` | Lightweight performance profiling |
| `booth_healthcheck.py` | System health checks |

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

**Requirements:**
- Microphone and camera
- Internet connection (for Google Speech Recognition and edge-tts)

### Run the Booth

```bash
python main.py
```

### Other Commands

```bash
# Run system health check
python main.py --healthcheck

# List all charity projects
python main.py --list-charities

# Run text-based demo (no camera needed)
python main.py --demo
```

## Conversation Flow

1. **Face Detection**: Robot asks visitor to look at camera
2. **Recognition Check**: If returning visitor, greets by name
3. **Consent**: Asks permission to collect name and phone
4. **Data Collection**: If consented, collects name and phone number
5. **Charity Introduction**: Introduces available charity categories
6. **Interest Matching**: Asks about visitor's interests
7. **Recommendations**: Presents matching charity projects
8. **Details**: Provides more info on selected projects
9. **Farewell**: Thanks visitor and says goodbye

## Charity Categories

The booth includes projects across these categories:
- التعليم (Education)
- الصحة (Health)
- كفالة الأيتام (Orphan Care)
- مكافحة الفقر (Poverty Relief)
- المياه (Water)
- المساجد (Mosques)
- الطوارئ والإغاثة (Emergency Relief)
- البيئة (Environment)

## Configuration

### Core Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `BOOTH_CAMERA_INDEX` | 0 | Camera device index |
| `BOOTH_FACE_TOLERANCE` | 0.55 | Face matching tolerance |
| `BOOTH_STORE_PHONE` | true | Store phone numbers |
| `BOOTH_CONSENT_ATTEMPTS` | 4 | Max consent retry attempts |

### Speech Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `BOOTH_TTS_PROVIDER` | edge | TTS: edge or elevenlabs |
| `BOOTH_STT_PROVIDER` | google | STT: google or whisper |
| `BOOTH_STT_LANGS` | ar-SA,ar-EG,ar-AE | Languages to try |

### Charity Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `BOOTH_CHARITY_DATA_PATH` | booth_charities.json | Charity data file |
| `BOOTH_CHARITY_MAX_RECS` | 3 | Max recommendations shown |
| `BOOTH_CHARITY_SHUFFLE` | true | Randomize recommendation order |

### Security Settings

| Variable | Description |
|----------|-------------|
| `BOOTH_DATA_KEY` | Fernet encryption key for face data |
| `BOOTH_DATA_HMAC_KEY` | HMAC key for data integrity |
| `BOOTH_DATA_REQUIRE_HMAC` | Reject data without valid HMAC |

## Keyboard Controls

During booth operation:
- **Y**: Yes (consent/confirm)
- **N**: No (decline)
- **Q**: Quit application

## External Services (Optional)

### OpenAI Whisper (STT)
```bash
export BOOTH_STT_PROVIDER=whisper
export OPENAI_API_KEY=your-key
```

### ElevenLabs (TTS)
```bash
export BOOTH_TTS_PROVIDER=elevenlabs
export ELEVENLABS_API_KEY=your-key
export ELEVENLABS_VOICE_ID=your-voice-id
```

## Adding New Charity Projects

Edit `booth_charities.json` or use the `CharityDatabase` API:

```python
from booth_charity import CHARITY_DB, CharityProject

new_project = CharityProject(
    id="custom_001",
    name_ar="اسم المشروع",
    name_en="Project Name",
    category="education",  # See CATEGORIES in booth_charity.py
    description_ar="وصف المشروع بالعربي",
    description_en="Project description in English",
    goal_amount=100000,
    raised_amount=25000,
    priority=2,
    tags=["education", "students"]
)

CHARITY_DB.add_project(new_project)
```

## Data Storage

- **Face data**: `booth_known_faces.json` (encrypted if `BOOTH_DATA_KEY` set)
- **Charity data**: `booth_charities.json` (auto-created with defaults)

## Profiling

Enable performance logging:
```bash
export BOOTH_PROFILE=1
export BOOTH_PROFILE_LOG=booth_profile.log
```

## License

MIT License - See LICENSE file for details.
