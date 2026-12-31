"""Persist the chosen speaker gain across restarts.

`set_volume` is otherwise session-scoped: a restart falls back to
`REACHY_SPEAKER_GAIN`. The last successful `set_volume` is written to
`<data_dir>/volume.json` and restored at startup (only if it is a sane
gain within the ceiling), so the loudness survives a reboot. Best
effort: a corrupt or unreadable file just means the env default wins.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def volume_path(data_dir: Path) -> Path:
    return Path(data_dir) / "volume.json"


def load_gain(data_dir: Path, default: float, ceiling: float = 8.0) -> float:
    try:
        with open(volume_path(data_dir)) as f:
            gain = float(json.load(f).get("gain"))
    except Exception:
        return default
    return gain if 0.0 <= gain <= ceiling else default


def save_gain(data_dir: Path, gain: float, ceiling: float = 8.0) -> bool:
    try:
        gain = float(gain)
    except (TypeError, ValueError):
        return False
    if not 0.0 <= gain <= ceiling:
        return False
    try:
        path = volume_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump({"gain": gain}, f)
        os.replace(tmp, path)
        return True
    except Exception:
        return False
