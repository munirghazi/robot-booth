# Booth setup

## 1. Install Python dependencies

Microphone uses **sounddevice** (no PyAudio/PortAudio needed).

```bash
cd /Users/ghazifarajallah/robot-booth
pip install -r requirements.txt
```

## 2. Run

```bash
python booth_robot.py
```

### Optional security

You can encrypt stored data by setting a Fernet key:

```powershell
$env:BOOTH_DATA_KEY="your_fernet_key_here"
```
