"""Persist the chosen MiniCPM voice across restarts.

`set_voice` is otherwise session-scoped: a restart falls back to
`MINICPM_VOICE`. The last successful `set_voice` is written to
`<data_dir>/voice.json` and restored at startup (only if it is still a
known voice), so a voice change survives a shell restart. Best effort:
a corrupt or unreadable file just means the env default wins.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .realtime.minicpm_client import MINICPM_VOICES


def voice_path(data_dir: Path) -> Path:
    return Path(data_dir) / "voice.json"


def load_voice(data_dir: Path, default: str) -> str:
    try:
        with open(voice_path(data_dir)) as f:
            name = str(json.load(f).get("voice", "")).strip().lower()
    except Exception:
        return default
    return name if name in MINICPM_VOICES else default


def save_voice(data_dir: Path, voice: str) -> bool:
    if voice not in MINICPM_VOICES:
        return False
    try:
        path = voice_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump({"voice": voice}, f)
        os.replace(tmp, path)
        return True
    except Exception:
        return False
