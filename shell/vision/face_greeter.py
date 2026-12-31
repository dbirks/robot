"""Lightweight background face recognizer for proactive home greetings.

Reads frames strictly from the shared ``CameraStream.latest()`` cache (ADR 0002)
and shares the lazy InsightFace ``_Faces`` holder with ``shell/robot_tools.py``
so the CPU model loads at most once. When ``known_faces_path`` does not exist
or is empty, it does zero model loading and zero inference.

No images or embeddings are ever written to the journal or disk by this module.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("shell.vision.face_greeter")

DEFAULT_INTERVAL_S = 2.0
DEFAULT_COOLDOWN_S = 120.0
DEFAULT_CONFIRM_HITS = 2
# Matches FaceTracker.identify's default. 0.35 was tuned for adults and left
# single-sample child registrations (Timmy, Forrest) scoring 0.30-0.34 on
# ordinary angles, so the greeter saw faces every tick and greeted nobody.
# Observed cross-person similarities stay <= 0.25, so 0.30 keeps margin.
DEFAULT_THRESHOLD = 0.30


def has_known_faces(path: Path) -> bool:
    """Cheap check before touching InsightFace: True iff >= 1 face is stored."""
    try:
        if not path.is_file():
            return False
        data = json.loads(path.read_text())
        return isinstance(data, dict) and len(data) > 0
    except Exception:
        return False


class FaceGreeter:
    """Polls ``camera.latest()`` and emits a greeting callback for known people."""

    def __init__(
        self,
        camera,
        faces,
        *,
        on_recognized: Callable[[str], None],
        journal=None,
        known_faces_path: Path = Path("data/known_faces.json"),
        interval_s: float = DEFAULT_INTERVAL_S,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        confirm_hits: int = DEFAULT_CONFIRM_HITS,
        threshold: float = DEFAULT_THRESHOLD,
        should_run: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera = camera
        self.faces = faces
        self.on_recognized = on_recognized
        self.journal = journal
        self.known_faces_path = Path(known_faces_path)
        self.interval_s = max(0.5, float(interval_s))
        self.cooldown_s = max(1.0, float(cooldown_s))
        self.confirm_hits = max(1, int(confirm_hits))
        self.threshold = float(threshold)
        self.should_run = should_run or (lambda: True)
        self.clock = clock

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._streaks: dict[str, int] = {}
        self._last_greeted: dict[str, float] = {}
        self._unidentified_ticks = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="face-greeter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def tick(self) -> list[str]:
        """Run one recognition check. Returns newly greeted names."""
        if not self.should_run():
            self._streaks.clear()
            return []
        if not has_known_faces(self.known_faces_path):
            # Also check an already-loaded tracker in case learn_face just saved in memory.
            tracker = getattr(self.faces, "_tracker", None)
            if not getattr(tracker, "known_faces", None):
                self._streaks.clear()
                return []
        latest = getattr(self.camera, "latest", None)
        frame = latest() if callable(latest) else None
        if frame is None:
            return []
        try:
            tracker = self.faces.get()
            if not tracker.known_faces:
                self._streaks.clear()
                return []
            found = tracker.detect(frame)
        except Exception as e:
            log.warning("face greeter check failed: %r", e)
            return []

        seen_now: set[str] = set()
        for f in found:
            try:
                name = tracker.identify(f["embedding"], threshold=self.threshold)
            except TypeError:
                name = tracker.identify(f["embedding"])
            if name:
                seen_now.add(str(name))

        if found and not seen_now:
            # Faces are in frame but nobody matches: the one symptom that
            # used to be invisible (only greeted names were journaled).
            # Throttled: one line per 30 ticks (~60 s at 2 s) is enough to
            # tell "kids don't match their stored embeddings" from "no faces".
            self._unidentified_ticks += 1
            if self._unidentified_ticks % 30 == 1:
                log.info("face greeter: %d face(s) detected, none matched a known face", len(found))
        # Keep streaks only for faces seen on this tick (require consecutive hits).
        for name in list(self._streaks):
            if name not in seen_now:
                del self._streaks[name]
        for name in seen_now:
            self._streaks[name] = self._streaks.get(name, 0) + 1

        now = self.clock()
        greeted: list[str] = []
        for name in sorted(seen_now):
            if self._streaks.get(name, 0) < self.confirm_hits:
                continue
            last = self._last_greeted.get(name)
            if last is not None and (now - last) < self.cooldown_s:
                continue
            self._last_greeted[name] = now
            greeted.append(name)
            if self.journal is not None:
                self.journal.write("face.recognized", name=name, count=len(found))
            try:
                self.on_recognized(name)
            except Exception as e:
                log.warning("face greeter callback failed for %s: %r", name, e)
        return greeted

    def _run(self) -> None:
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.interval_s)
