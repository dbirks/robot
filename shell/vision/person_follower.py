"""Fast local head + body-base person/face follower (the 'cerebellum' loop).

MiniCPM-o sees 1 fps video and should NOT chase pixels with repeated look_*
tool calls. Instead, this loop reads ``CameraStream.latest()`` (ADR 0002 —
zero extra camera open), detects faces via the shared lazy InsightFace
``_Faces`` holder, and smoothly feeds head (yaw, pitch) plus clamped base
rotation (``body_yaw``) into ``MotionOwner`` (50 Hz critically damped spring).

MiniCPM-o toggles it with the ``follow_me`` tool. Off by default until asked
(or configured).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable

log = logging.getLogger("shell.vision.person_follower")

DEFAULT_INTERVAL_S = 0.20  # ~5 Hz local reflex loop
DEADBAND_X = 0.06  # normalized horizontal center deadband (+/-6%)
DEADBAND_Y = 0.08  # normalized vertical center deadband (+/-8%)
GAIN_YAW_DEG = 32.0  # deg step factor per normalized x error
GAIN_PITCH_DEG = 20.0  # deg step factor per normalized y error
MAX_STEP_DEG = 8.0  # cap per-tick jump for smooth tracking
BODY_TRANSFER_DEG = 22.0  # when |head_yaw| exceeds this, rotate the base
MAX_BODY_YAW_DEG = 60.0  # cable-safety clamp
SEARCH_AFTER_S = 2.5  # gentle sweep if target vanishes for this long
SEARCH_PERIOD_S = 8.0
SEARCH_SWEEP_DEG = 30.0


class PersonFollower:
    """Smooth face-centering + base-rotation loop over ``CameraStream.latest()``."""

    def __init__(
        self,
        camera,
        motion,
        faces,
        *,
        journal=None,
        interval_s: float = DEFAULT_INTERVAL_S,
        max_body_yaw_deg: float = MAX_BODY_YAW_DEG,
        should_run: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera = camera
        self.motion = motion
        self.faces = faces
        self.journal = journal
        self.interval_s = max(0.05, float(interval_s))
        self.max_body_yaw_deg = max(0.0, float(max_body_yaw_deg))
        self.should_run = should_run or (lambda: True)
        self.clock = clock

        self._lock = threading.Lock()
        self._enabled = False
        self._target_name: str | None = None
        self._pitch_deg = 0.0
        self._last_seen_t = 0.0
        self._sweep_t0 = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def target_name(self) -> str | None:
        with self._lock:
            return self._target_name

    def set_enabled(self, enabled: bool, *, person: str = "") -> dict:
        name = person.strip() or None
        now = self.clock()
        with self._lock:
            self._enabled = bool(enabled)
            self._target_name = name if enabled else None
            self._last_seen_t = now
            self._sweep_t0 = now
        if self.journal is not None:
            self.journal.write("follow.changed", enabled=bool(enabled), person=name)
        return {"ok": True, "following": bool(enabled), "person": name}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="person-follower", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _pick_face(self, tracker, found: list[dict], target_name: str | None) -> dict | None:
        if not found:
            return None
        if not target_name:
            return found[0]  # largest face
        want = target_name.lower()
        for f in found:
            try:
                name = tracker.identify(f["embedding"])
            except Exception:
                name = None
            if name and str(name).lower() == want:
                return f
        return None

    def tick(self) -> bool:
        """One tracking step. Returns True if a target face was actively tracked."""
        with self._lock:
            enabled = self._enabled
            target_name = self._target_name
        if not enabled or not self.should_run():
            return False

        latest = getattr(self.camera, "latest", None)
        frame = latest() if callable(latest) else None
        if frame is None:
            return False

        try:
            tracker = self.faces.get()
            found = tracker.detect(frame)
        except Exception as e:
            log.warning("person follower detect failed: %r", e)
            return False

        now = self.clock()
        face = self._pick_face(tracker, found, target_name)
        if face is None:
            # Gentle bounded search sweep if nobody is visible for a few seconds.
            if now - self._last_seen_t >= SEARCH_AFTER_S:
                phase = 2.0 * math.pi * (now - self._sweep_t0) / SEARCH_PERIOD_S
                sweep = SEARCH_SWEEP_DEG * math.sin(phase)
                self.motion.look_at(sweep, 0.0, hold_s=None, source="face")
            return False

        self._last_seen_t = now
        cx, cy = face["center"]
        err_x = float(cx) - 0.5  # >0 = face is to the right of image
        err_y = float(cy) - 0.5  # >0 = face is below center

        cur_yaw = float(self.motion.gaze_target_yaw_deg)
        cur_body = float(getattr(self.motion, "body_yaw_deg", 0.0))

        # Reachy sign convention: +yaw turns LEFT, so a face on the right (err_x > 0)
        # needs a negative yaw step (fixed earlier in greeter_scan 1349fd3).
        dyaw = 0.0
        if abs(err_x) > DEADBAND_X:
            dyaw = max(-MAX_STEP_DEG, min(MAX_STEP_DEG, -err_x * GAIN_YAW_DEG))
        dpitch = 0.0
        if abs(err_y) > DEADBAND_Y:
            dpitch = max(-MAX_STEP_DEG, min(MAX_STEP_DEG, err_y * GAIN_PITCH_DEG))

        new_yaw = cur_yaw + dyaw
        new_pitch = max(-25.0, min(25.0, self._pitch_deg + dpitch))
        self._pitch_deg = new_pitch

        # Transfer excess head yaw into smooth clamped base rotation so the robot
        # follows people across the room while keeping its neck comfortable.
        if abs(new_yaw) > BODY_TRANSFER_DEG and hasattr(self.motion, "set_body_yaw"):
            excess = new_yaw - math.copysign(BODY_TRANSFER_DEG, new_yaw)
            new_body = max(-self.max_body_yaw_deg, min(self.max_body_yaw_deg, cur_body + excess))
            applied = new_body - cur_body
            new_yaw -= applied
            self.motion.set_body_yaw(new_body, max_deg=self.max_body_yaw_deg)

        self.motion.look_at(new_yaw, new_pitch, hold_s=None, source="face")
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.interval_s)
