"""Robot tool handlers for the shell.

The tool schemas (TOOLS) and most handlers still come from the legacy
app/robot_tools.py during the migration window; this module overrides the
ones whose legacy implementation breaks a shell invariant:

- vision tools: the legacy grabber fell back to cv2.VideoCapture(0) and the
  legacy FaceTracker held the camera open permanently. Here frames come from
  shell/camera.py, which never opens the device while the daemon holds it.
- motion tools (added with shell/motion): every pose goes through the single
  MotionOwner, never a direct goto_target racing the control loop.

Every handler returns a JSON-serializable dict and never raises.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("shell.robot_tools")

NOT_CONNECTED = {"ok": False, "error": "Robot not connected"}


def _guard(fn: Callable[..., dict]) -> Callable[..., dict]:
    # The name is resolved once, here, and never read inside `wrapped`:
    # `functools.partial` and callable class instances have no __name__, and
    # reading it in the `except` block would raise from the one place where a
    # raise escapes the never-raise contract, while reading it to stamp the
    # wrapper raises before the wrapper exists at all.
    name = getattr(fn, "__name__", None)
    label = name if isinstance(name, str) else repr(fn)

    def wrapped(**kwargs: Any) -> dict:
        try:
            return fn(**kwargs)
        except Exception as e:  # the never-raise contract, enforced once
            log.warning("tool %s failed: %r", label, e)
            return {"ok": False, "error": str(e)}

    wrapped.__name__ = label
    return wrapped


class _Faces:
    """Lazy InsightFace (CPU, ~1-2 s to load): built on the first face tool
    call, never at startup, and never given the camera."""

    def __init__(self) -> None:
        self._tracker = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._tracker is None:
                from app.face_tracker import FaceTracker

                self._tracker = FaceTracker()
            return self._tracker


def make_vision_handlers(
    camera,
    *,
    data_dir: Path = Path("data"),
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    faces: _Faces | None = None,
) -> dict[str, Callable[..., dict]]:
    faces = faces or _Faces()
    # A text-only chat LLM (Granite) pairs with a small separate VLM server:
    # VISION_BASE_URL/VISION_MODEL; unset = the chat LLM must have --mmproj.
    base_url = llm_base_url or os.getenv("VISION_BASE_URL") or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
    model = llm_model or os.getenv("VISION_MODEL") or os.getenv("LLM_MODEL", "qwen3.5-4b")
    face_lock = threading.Lock()

    def _frame():
        # Frames come from the one camera owner: when a CameraStream is running for
        # the greeter, `latest()` is its cached frame and this module never opens
        # the device (ADR 0002). With no stream, the grabber's open-per-grab path
        # still applies, and its speakable RuntimeError is the contract.
        latest = getattr(camera, "latest", None)
        frame = latest() if callable(latest) else None
        if frame is not None:
            return frame
        return camera.grab()

    @_guard
    def take_snapshot(**_kw: Any) -> dict:
        import cv2

        frame = _frame()
        out_dir = data_dir / "snapshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"snapshot_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        return {"ok": True, "path": str(path)}

    @_guard
    def describe_scene(question: str = "", **_kw: Any) -> dict:
        # Needs a vision-capable model behind base_url: llama-server with
        # --mmproj (GET /props -> modalities.vision). Goes straight to
        # llama-server, not through the name-fixing proxy (no speech here).
        import cv2
        from openai import OpenAI

        frame = _frame()
        h, w = frame.shape[:2]
        if w > 448:
            frame = cv2.resize(frame, (448, int(h * 448 / w)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return {"ok": False, "error": "Could not encode camera frame"}
        b64 = base64.b64encode(buf.tobytes()).decode()
        prompt = question or "Describe what you see briefly in 1-2 sentences."
        client = OpenAI(base_url=base_url, api_key=os.getenv("LLM_API_KEY", "not-needed"), timeout=30.0)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=128,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return {"ok": True, "description": resp.choices[0].message.content or ""}

    @_guard
    def identify_face(**_kw: Any) -> dict:
        frame = _frame()
        with face_lock:
            ft = faces.get()
            found = ft.detect(frame)
            if not found:
                return {"ok": False, "error": "No face detected in frame"}
            results = []
            for f in found:
                name = ft.identify(f["embedding"])
                results.append({"name": name, "recognized": name is not None})
        return {"ok": True, "faces": results, "count": len(results)}

    @_guard
    def learn_face(name: str = "", **_kw: Any) -> dict:
        if not name:
            return {"ok": False, "error": "No name provided"}
        frame = _frame()
        with face_lock:
            ft = faces.get()
            found = ft.detect(frame)
            if not found:
                return {"ok": False, "error": "No face detected in frame"}

            # Register the largest face that is NOT already recognized: the
            # largest face in frame is often David standing behind the kid
            # being taught, and registering him under the kid's name makes
            # every later identify return the wrong person. If every face
            # is already known, refuse instead of overwriting a stranger
            # with a duplicate of someone already stored.
            def _recognized(f):
                try:
                    return ft.identify(f["embedding"])
                except TypeError:
                    return ft.identify(f["embedding"])

            unrecognized = [f for f in found if not _recognized(f)]
            if not unrecognized:
                return {
                    "ok": False,
                    "error": "Every face in frame is already known - move the new person closer or alone in frame",
                    "known_faces": list(ft.known_faces.keys()),
                }
            face = unrecognized[0]  # largest unrecognized (detect sorts by area)
            ft.register_face(name, face["embedding"])
            known = list(ft.known_faces.keys())
        try:
            import cv2

            thumbs = data_dir / "face_thumbnails"
            thumbs.mkdir(parents=True, exist_ok=True)
            x1, y1, x2, y2 = face["bbox"]
            h, w = frame.shape[:2]
            crop = frame[max(0, y1 - 30) : min(h, y2 + 30), max(0, x1 - 30) : min(w, x2 + 30)]
            cv2.imwrite(str(thumbs / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception as e:
            log.warning("face thumbnail for %s failed: %r", name, e)
        return {"ok": True, "name": name, "known_faces": known}

    @_guard
    def forget_face(name: str = "", **_kw: Any) -> dict:
        if not name:
            return {"ok": False, "error": "No name provided"}
        with face_lock:
            ft = faces.get()
            if name not in ft.known_faces:
                return {"ok": False, "error": f"No face named '{name}' found", "known_faces": list(ft.known_faces)}
            del ft.known_faces[name]
            ft._save_faces()
            return {"ok": True, "forgotten": name, "known_faces": list(ft.known_faces)}

    return {
        "take_snapshot": take_snapshot,
        "describe_scene": describe_scene,
        "identify_face": identify_face,
        "learn_face": learn_face,
        "forget_face": forget_face,
    }


LOOK_ANGLE_DEG = 30.0
LOOK_HOLD_S = 6.0  # then the gaze drifts home (or back to whoever wakes him)


def load_sdk_sound(name: str, rate: int = 16000):
    """An SDK asset (e.g. wake_up.wav) as mono int16 at `rate`, or None."""
    import importlib.resources

    import numpy as np
    import soundfile as sf

    path = Path(str(importlib.resources.files("reachy_mini") / "assets" / name))
    if not path.exists():
        return None
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    if sr != rate:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, rate)
        data = resample_poly(data, rate // g, sr // g)
    return np.clip(data * 32767.0, -32768, 32767).astype(np.int16)


PEEKABOO_COOLDOWN_S = 5.0  # stops LLM retry storms while peekaboo plays

FOLLOW_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "follow_me",
            "description": (
                "Turn smooth local face/head/body tracking on or off so Reachy follows a person "
                "walking around the room automatically. Use enabled=true to start following "
                "(optionally pass person='name' to follow a specific learned family member), "
                "or enabled=false to stop following."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "enabled": {
                        "type": "boolean",
                        "description": "True to start following, false to stop.",
                    },
                    "person": {
                        "type": "string",
                        "description": "Optional name of a learned person to follow (empty = anyone closest/largest).",
                    },
                },
                "required": ["enabled"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look_around",
            "description": (
                "Slowly scan the room left, center, and right with both head and base so you can "
                "see what is around you through the camera."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


TURN_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "turn_to",
            "description": (
                "Turn Reachy's head AND base toward a direction and STAY there - unlike look_left/look_right "
                "(which drift back to center after a few seconds) and unlike look_around (which scans left, "
                "center, right and returns). Use when asked to face left, face right, turn around, look that "
                "way, or keep looking at something to one side. direction: 'left', 'right', or 'center' "
                "(back to facing forward). degrees: how far to turn the head (10-45, default 35); the base "
                "swivels up to 30 degrees the same way."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "description": "Which way to face: left, right, or center.",
                        "enum": ["left", "right", "center"],
                    },
                    "degrees": {
                        "type": "number",
                        "description": "Head turn angle in degrees, 10-45 (default 35). Ignored for center.",
                    },
                },
                "required": ["direction"],
            },
        },
    },
]


def make_motion_handlers(
    robot, motion, *, play_sound: Callable[[str], None] | None = None, rng=None, clock=None, follower=None
):
    """Motion tools on the single MotionOwner. Fire-and-forget: they return
    as soon as the intent is queued; the owner plays it out.

    `clock` exists for the dance journal rate-limit, which is the one behaviour here that
    depends on wall time; the tests inject a fake rather than sleeping (same reason as `rng`).
    """
    import random

    from . import journal as J
    from .motion import dances, emotes, nod_animation, shake_animation
    from .motion.kinematics import pose6, pose_matrix
    from .motion.owner import SLEEP_ANTENNAS, SLEEP_HEAD_POSE

    rng = rng or random.Random()
    clock = clock or time.monotonic

    def _ready() -> dict | None:
        if not robot.connected or motion is None:
            return dict(NOT_CONNECTED)
        return None

    def _woken() -> None:
        # Asleep is one state, not a pose (issue #36): any request that needs
        # the head moves that same state, so being asked to nod also reopens
        # the microphone. MotionOwner.wake() is the only path back up.
        motion.wake()

    @_guard
    def look_left(**_kw: Any) -> dict:
        if err := _ready():
            return err
        _woken()
        motion.look_at(LOOK_ANGLE_DEG, hold_s=LOOK_HOLD_S, source="tool")
        return {"ok": True, "action": "look_left"}

    @_guard
    def look_right(**_kw: Any) -> dict:
        if err := _ready():
            return err
        _woken()
        motion.look_at(-LOOK_ANGLE_DEG, hold_s=LOOK_HOLD_S, source="tool")
        return {"ok": True, "action": "look_right"}

    @_guard
    def look_center(**_kw: Any) -> dict:
        if err := _ready():
            return err
        _woken()
        motion.center()
        return {"ok": True, "action": "look_center"}

    @_guard
    def nod(**_kw: Any) -> dict:
        if err := _ready():
            return err
        _woken()
        motion.play(nod_animation())
        return {"ok": True, "action": "nod"}

    @_guard
    def shake_head(**_kw: Any) -> dict:
        if err := _ready():
            return err
        _woken()
        motion.play(shake_animation())
        return {"ok": True, "action": "shake_head"}

    _last_peekaboo_t = [-1e9]

    @_guard
    def peekaboo(**_kw: Any) -> dict:
        if err := _ready():
            return err
        now = clock()
        if now - _last_peekaboo_t[0] < PEEKABOO_COOLDOWN_S:
            return {
                "ok": False,
                "error": "Already playing peekaboo right now. Do NOT call peekaboo again — just wait and react naturally.",
                "retry": False,
            }
        hide_s = rng.uniform(1.0, 4.0)  # the suspense

        def sequence(mini) -> None:
            mini.goto_target(head=SLEEP_HEAD_POSE, antennas=SLEEP_ANTENNAS, duration=1.0)
            time.sleep(hide_s)
            if play_sound is not None:
                play_sound("wake_up.wav")  # lands ON the pop-up: enqueue is instant
            mini.goto_target(head=pose_matrix(pose6(pitch=-10)), antennas=[0.5, 0.5], duration=0.2)
            time.sleep(0.8)
            mini.goto_target(head=pose_matrix(pose6()), antennas=[-0.1745, 0.1745], duration=0.8)

        _woken()
        if not motion.exclusive("peekaboo", sequence):
            return {
                "ok": False,
                "error": "Busy with another move right now. Do NOT retry immediately — wait for it to finish.",
                "retry": False,
            }
        _last_peekaboo_t[0] = now
        return {"ok": True, "action": "peekaboo"}

    @_guard
    def follow_me(enabled: bool = True, person: str = "", **_kw: Any) -> dict:
        if err := _ready():
            return err
        if follower is None:
            return {"ok": False, "error": "Person follower is not enabled in this mode"}
        _woken()
        return follower.set_enabled(bool(enabled), person=str(person or ""))

    @_guard
    def turn_to(direction: str = "", degrees: float = 35.0, **_kw: Any) -> dict:
        """Face a direction and stay there: persistent head gaze (hold_s=None,
        so the tick never re-centers it) plus a persistent base yaw."""
        if err := _ready():
            return err
        name = str(direction or "").strip().lower()
        if name not in ("left", "right", "center"):
            return {"ok": False, "error": f"Unknown direction: {direction}", "available": ["left", "right", "center"]}
        _woken()
        if name == "center":
            motion.center()
            return {"ok": True, "action": "turn_to", "direction": "center", "head_deg": 0.0, "base_deg": 0.0}
        try:
            head = max(10.0, min(45.0, float(degrees)))
        except (TypeError, ValueError):
            head = 35.0
        sign = 1.0 if name == "left" else -1.0  # +yaw = left, same convention as look_left
        body = sign * min(head, 30.0)  # base swivels less than the head (cable safety)
        motion.look_at(sign * head, hold_s=None, source="tool")
        motion.set_body_yaw(body)
        return {
            "ok": True,
            "action": "turn_to",
            "direction": name,
            "head_deg": sign * head,
            "base_deg": motion.body_yaw_deg,
        }

    @_guard
    def look_around(**_kw: Any) -> dict:
        """Slow room scan (head + safe clamped base) so the 1 fps omni camera sees the room."""
        if err := _ready():
            return err
        import math

        def sequence(mini) -> None:
            steps = [
                (35.0, 30.0, 1.1),  # sweep left
                (0.0, 0.0, 1.0),  # pause center
                (-35.0, -30.0, 1.1),  # sweep right
                (0.0, 0.0, 1.0),  # back to center
            ]
            for head_yaw, body_yaw, dur in steps:
                mini.goto_target(
                    head=pose_matrix(pose6(yaw=head_yaw, degrees=True)),
                    antennas=[-0.1745, 0.1745],
                    body_yaw=math.radians(body_yaw),
                    duration=dur,
                )
                time.sleep(0.35)

        _woken()
        if not motion.exclusive("look_around", sequence):
            return {
                "ok": False,
                "error": "Busy with another move right now. Do NOT retry immediately.",
                "retry": False,
            }
        return {"ok": True, "action": "look_around"}

    @_guard
    def go_to_sleep(**_kw: Any) -> dict:
        if err := _ready():
            return err
        # The flag moves even when the head is mid-move: the pose queues behind
        # it, but the microphone closes now, because he must never keep
        # answering the room lying down (issue #36).
        if not motion.sleep(reason="tool"):
            return {"ok": True, "action": "already_sleeping"}
        return {"ok": True, "action": "sleeping"}

    @_guard
    def play_emotion(emotion: str = "", **_kw: Any) -> dict:
        """Whole-body gesture from the emotion library, on the one motion owner.

        Replaces the legacy bridge handler (issue #22 deletes `app/robot_tools.py`, whose version
        also had to load keyframes through `app/emotion_loader.py` and the legacy keyframe type).
        Three behaviours changed on the way over, each because the old one would have hurt us at
        the booth:

        * an unreadable library no longer reports `Unknown emotion`. The old message told the
          model the word it used does not exist, which invites a retry - and a retry queues
          behind an animation that is already in flight, the same shape as tonight's snapshot
          pile-in;
        * it does not preempt. `preempt=True, priority=1` used to yank the head off whoever he was
          looking at, mid-sentence;
        * the result says what was reserved (keyframes, real duration, whether it woke him), and
          the failure path is offline-only by construction - "ok: true" over an unpowered servo
          bus is exactly how the camera tool lied earlier tonight.
        """
        if err := _ready():
            return err
        name = str(emotion or "").strip().lower()
        if not name:
            return {
                "ok": False,
                "error": "No emotion specified",
                "available": list(emotes.EMOTE_NAMES),
            }
        journal = getattr(motion, "journal", None)
        try:
            anim = emotes.load(name)
        except emotes.UnknownEmote:
            # Says nothing about the library, because it isn't the library's problem; the model
            # just picks a word from `available`.
            return {
                "ok": False,
                "error": f"Unknown emotion: {name}",
                "available": list(emotes.EMOTE_NAMES),
            }
        except emotes.EmoteUnavailable as e:
            # Names the real fault and forbids the retry: this is a box-setup problem
            # (scripts/fetch_emotions.py), not a wrong word, and no other emotion will work
            # either while the library cannot be read.
            error = (
                f"The emotion library is not readable on this box ({e.name}); do not try another "
                "emotion - answer in words instead"
            )
            if journal is not None:
                journal.write(J.EMOTION_PLAYED, name=name, ok=False, error=error[:120])
            return {"ok": False, "error": error, "retry": False}

        was_asleep = bool(getattr(motion, "sleeping", False))
        _woken()  # issue #36: a request that needs the head reopens the microphone as well
        motion.play(anim)
        seconds = round(sum(kf.duration for kf in anim.keyframes), 2)
        if journal is not None:
            journal.write(
                J.EMOTION_PLAYED,
                name=name,
                ok=True,
                keyframes=len(anim.keyframes),
                duration_s=seconds,
                woke=was_asleep,
            )
        return {
            "ok": True,
            "action": "play_emotion",
            "emotion": name,
            "duration_s": seconds,
            "woke": was_asleep,
        }

    _dance_journal_t: dict[str, float] = {}

    @_guard
    def dance(move: str = "", **_kw: Any) -> dict:
        """A dance routine from the vendor's dances library, on the same owner and the same
        keyframe math as `play_emotion`.

        Deliberately NOT in `shell.tools.STATE_CHANGING` - see the comment on that set. The
        containment is physical rather than attentional and all of it is inherited from the
        emote path: priority 0 with no preemption (it overlays the gaze instead of yanking it),
        `REACHY_DANCE_MAX_S` scaling a too-long routine, and `tools.exclude: [dance]` per room
        for an operator who wants the option gone entirely.
        """
        if err := _ready():
            return err
        name = str(move or "").strip().lower()
        if not name:
            return {
                "ok": False,
                "error": "No dance specified",
                "available": list(dances.DANCE_NAMES),
            }
        journal = getattr(motion, "journal", None)
        try:
            anim = dances.load(name)
        except dances.UnknownDance:
            return {
                "ok": False,
                "error": f"Unknown dance: {name}",
                "available": list(dances.DANCE_NAMES),
            }
        except dances.DanceUnavailable as e:
            # The same lie must not be available here twice: an unreadable pack reported as a bad
            # word gets retried, and a retry queues behind the animation already in flight.
            error = (
                f"The dance library is not readable on this box ({e.name}); do not try another "
                "dance - answer in words instead"
            )
            if journal is not None:
                # Never rate-limited: "the pack is missing" arriving once is exactly the row
                # someone needs to see at the table.
                journal.write(J.DANCE_PLAYED, name=name, ok=False, error=error[:120])
            return {"ok": False, "error": error, "retry": False}

        was_asleep = bool(getattr(motion, "sleeping", False))
        _woken()  # issue #36: a request that needs the head reopens the microphone as well
        motion.play(anim)  # no preempt: it queues behind the live gaze
        seconds = round(sum(kf.duration for kf in anim.keyframes), 2)
        now = clock()
        if journal is not None and now - _dance_journal_t.get(name, -1e9) >= dances.DANCE_JOURNAL_S:
            # Rate-limited per name, the way MOTION_SCAN and the greeter suppression row are.
            _dance_journal_t[name] = now
            journal.write(
                J.DANCE_PLAYED,
                name=name,
                ok=True,
                keyframes=len(anim.keyframes),
                duration_s=seconds,
                woke=was_asleep,
            )
        return {
            "ok": True,
            "action": "dance",
            "move": name,
            "duration_s": seconds,
            "woke": was_asleep,
        }

    return {
        "look_left": look_left,
        "look_right": look_right,
        "look_center": look_center,
        "nod": nod,
        "shake_head": shake_head,
        "peekaboo": peekaboo,
        "go_to_sleep": go_to_sleep,
        "play_emotion": play_emotion,
        "dance": dance,
        "follow_me": follow_me,
        "look_around": look_around,
        "turn_to": turn_to,
    }


def make_speaker_volume_handler(speaker, journal=None, gain_max: float = 8.0, persist_gain=None):
    """Adjust ``SpeakerOwner.gain`` directly (fixes direct ALSA hw:N,M where
    ``wpctl @DEFAULT_SINK@`` changes the laptop speakers instead of Reachy)."""
    from . import volume as V

    # Hayley's peaks sit around 0.12-0.16 (-16 to -18 dBFS), ~5-6x quieter
    # than the old Qwen3-TTS stream. Reported as a plain 0-100% of the
    # ceiling (hardware PCM is pinned at 100% by SpeakerOwner.open), so
    # "500%" never appears to the model.
    ALSA_MAX_GAIN = float(gain_max)

    def _percent(gain: float) -> int:
        return round(gain / ALSA_MAX_GAIN * 100)

    @_guard
    def set_volume(level: str = "louder", **_kw: Any) -> dict:
        current = float(speaker.gain)
        if V.is_read_request(level):
            return {
                "ok": True,
                "volume_percent": _percent(current),
                "changed": False,
                "at_max": current >= ALSA_MAX_GAIN,
                "at_min": current <= V.MIN_GAIN,
                "ceiling_percent": 100,
            }
        key = str(level).strip().lower()
        if key in V.STEPS:
            target = V.clamp_gain(current * V.STEPS[key], ceiling=ALSA_MAX_GAIN)
        elif key in V.NAMED:
            target = V.clamp_gain(V.NAMED[key] * 4.0, ceiling=ALSA_MAX_GAIN)
        elif "%" in key or _is_percent_number(key):
            try:
                target = V.clamp_gain(float(key.rstrip("% ")) / 100.0 * ALSA_MAX_GAIN, ceiling=ALSA_MAX_GAIN)
            except ValueError:
                return {"ok": False, "error": f"Unknown volume level: {level}. Try: louder, quieter, or '80%'"}
        else:
            parsed = V.parse_level(key)
            if parsed is None:
                return {"ok": False, "error": f"Unknown volume level: {level}. Try: louder, quieter, or '80%'"}
            target = V.clamp_gain(parsed, ceiling=ALSA_MAX_GAIN)
        speaker.gain = target
        log.info("speaker gain %.2f -> %.2f (level=%s)", current, target, level)
        if persist_gain is not None:
            try:
                persist_gain(target)
            except Exception:
                pass  # persistence must never fail a volume change
        if journal is not None:
            from . import journal as J

            journal.write(J.SPEAKER_VOLUME, previous=current, gain=target, level=key)
        return {
            "ok": True,
            "volume_percent": _percent(target),
            "previous_percent": _percent(current),
            "at_max": target >= ALSA_MAX_GAIN,
            "at_min": target <= V.MIN_GAIN,
            "clipping_risk": target > 0.92 * ALSA_MAX_GAIN,
        }

    def _is_percent_number(k: str) -> bool:
        try:
            return float(k) > 3.0
        except ValueError:
            return False

    return {"set_volume": set_volume}


WEATHER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": (
            "Get current live weather and today's/tomorrow's forecast (temperature, conditions, "
            "high/low, chance of rain/snow). Use this instead of web_search for weather questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City/state to check (optional; omit to use the robot's current location).",
                }
            },
            "required": [],
        },
    },
}


BROWSE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "browse_page",
        "description": (
            "Open a webpage in a headless browser (via playwright-cli) and read its content when "
            "web_search snippets are not enough. Pass an http/https URL (e.g. from web_search) "
            "and optionally `find` text to focus on matching parts of the page."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The http:// or https:// URL to open.",
                },
                "find": {
                    "type": "string",
                    "description": "Optional text to search for on the page (e.g. a tracking number or heading).",
                },
            },
            "required": ["url"],
        },
    },
}


def make_web_handlers(
    *,
    default_location: str = "",
    searxng_url: str = "",
    ddgs_cls=None,
    http_get=None,
    run_cmd=None,
) -> dict[str, Callable[..., dict]]:
    """Resilient web_search (self-hosted SearXNG when SEARXNG_URL is set, with
    ddgs backend fallback), live get_weather (wttr.in), and browse_page
    (pnpx @playwright/cli)."""
    import subprocess
    import tempfile
    from urllib.parse import quote, urlsplit

    @_guard
    def web_search(query: str = "", **_kw: Any) -> dict:
        import httpx

        q = str(query or "").strip()
        if not q:
            return {"ok": False, "error": "No query provided"}
        sx = (searxng_url or os.getenv("SEARXNG_URL", "")).strip().rstrip("/")
        if sx:
            try:
                getter = http_get or httpx.get
                resp = getter(f"{sx}/search", params={"q": q, "format": "json"}, timeout=6.0, follow_redirects=True)
                resp.raise_for_status()
                data = resp.json()
                results = data.get("results") or []
                if results:
                    snippets = [
                        {
                            "title": str(r.get("title", "")),
                            "url": str(r.get("url", "")),
                            "body": str(r.get("content", "") or r.get("body", "")),
                        }
                        for r in results[:4]
                    ]
                    out: dict[str, Any] = {"ok": True, "backend": "searxng", "results": snippets}
                    answers = data.get("answers") or []
                    if answers:
                        out["answers"] = [str(a) for a in answers[:2]]
                    return out
            except Exception as e:
                log.warning("web_search searxng failed for %r: %r", q, e)
        cls = ddgs_cls
        if cls is None:
            from ddgs import DDGS as cls
        last_err: Exception | None = None
        for backend in ("brave", "bing", "auto"):
            try:
                results = list(cls().text(q, region="us-en", max_results=4, backend=backend))
                if results:
                    snippets = [
                        {
                            "title": str(r.get("title", "")),
                            "url": str(r.get("href", "") or r.get("url", "")),
                            "body": str(r.get("body", "")),
                        }
                        for r in results
                    ]
                    return {"ok": True, "backend": backend, "results": snippets}
            except Exception as e:
                last_err = e
                log.warning("web_search backend=%s failed for %r: %r", backend, q, e)
        return {"ok": False, "error": str(last_err or "No results found.")}

    @_guard
    def browse_page(url: str = "", find: str = "", **_kw: Any) -> dict:
        target = str(url or "").strip()
        parsed = urlsplit(target)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return {"ok": False, "error": "URL must start with http:// or https://"}
        runner = run_cmd or subprocess.run
        session = f"reachy-{int(time.time() * 1000) % 1000000}"
        cwd = tempfile.gettempdir()
        base = ["pnpx", "@playwright/cli", f"-s={session}"]
        try:
            op = runner([*base, "open", target], capture_output=True, text=True, timeout=12, cwd=cwd)
            if op.returncode != 0:
                err = (op.stderr or op.stdout or "open failed").strip()[:400]
                return {"ok": False, "error": err}
            needle = str(find or "").strip()
            snap_cmd = [*base, "find", needle] if needle else [*base, "snapshot"]
            sn = runner(snap_cmd, capture_output=True, text=True, timeout=10, cwd=cwd)
            content = (sn.stdout or op.stdout or "").strip()
            if len(content) > 2000:
                content = content[:2000] + "\n...(truncated)"
            return {"ok": True, "url": target, "content": content}
        finally:
            try:
                runner([*base, "close"], capture_output=True, text=True, timeout=5, cwd=cwd)
            except Exception:
                pass

    @_guard
    def get_weather(location: str = "", **_kw: Any) -> dict:
        import httpx

        loc = str(location or "").strip() or default_location or os.getenv("REACHY_LOCATION", "").strip()
        url = f"https://wttr.in/{quote(loc)}?format=j1" if loc else "https://wttr.in/?format=j1"
        getter = http_get or httpx.get
        resp = getter(url, timeout=6.0, follow_redirects=True)
        resp.raise_for_status()
        data = resp.json()
        cur = (data.get("current_condition") or [{}])[0]
        area = (data.get("nearest_area") or [{}])[0]
        city = ((area.get("areaName") or [{}])[0]).get("value", loc or "here")
        region = ((area.get("region") or [{}])[0]).get("value", "")
        days = data.get("weather") or []

        def _day_summary(d: dict) -> dict:
            hourly = d.get("hourly") or []
            rain_max = max((int(h.get("chanceofrain", 0) or 0) for h in hourly), default=0)
            snow_max = max((int(h.get("chanceofsnow", 0) or 0) for h in hourly), default=0)
            desc = ""
            if hourly:
                mid = hourly[min(4, len(hourly) - 1)]
                desc = ((mid.get("weatherDesc") or [{}])[0]).get("value", "")
            return {
                "date": d.get("date", ""),
                "high_f": d.get("maxtempF"),
                "low_f": d.get("mintempF"),
                "condition": desc,
                "chance_of_rain_pct": rain_max,
                "chance_of_snow_pct": snow_max,
            }

        return {
            "ok": True,
            "location": f"{city}, {region}".strip(", "),
            "temp_f": cur.get("temp_F"),
            "feels_like_f": cur.get("FeelsLikeF"),
            "condition": ((cur.get("weatherDesc") or [{}])[0]).get("value", ""),
            "humidity_pct": cur.get("humidity"),
            "wind_mph": cur.get("windspeedMiles"),
            "today": _day_summary(days[0]) if len(days) > 0 else None,
            "tomorrow": _day_summary(days[1]) if len(days) > 1 else None,
        }

    return {"web_search": web_search, "get_weather": get_weather, "browse_page": browse_page}


VOICE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_voice",
            "description": (
                "Change Reachy's speaking voice. Available voices: default, hayley, little-my-90s, hayley-parent-trap. "
                "Use this when asked to change voice, sound different, or use a different voice. "
                "The change takes effect when the next session starts (a short reconnect)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "voice": {
                        "type": "string",
                        "description": "One of: default, hayley, little-my-90s, hayley-parent-trap.",
                        "enum": ["default", "hayley", "little-my-90s", "hayley-parent-trap"],
                    }
                },
                "required": ["voice"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_voices",
            "description": (
                "List the voices Reachy can speak in and which one is current. "
                "Available voices: default, hayley, little-my-90s, hayley-parent-trap. Use when asked "
                "what voices are available or which voice Reachy is using."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def make_voice_handlers(*, get_voice: Callable[[], str], set_voice_fn: Callable[[str], bool]):
    """MiniCPM voice tools. The known list is the bridge's installed voices
    (MINICPM_VOICES); there is no server endpoint to query, so the schema
    description and this list are the source of truth until the bridge grows
    one. Deliberately NOT in shell.tools.STATE_CHANGING: MiniCPM mode has no
    attention lease (confidence is always 1.0), and the dashboard AST gate
    cannot see shell-native schemas."""
    from .realtime.minicpm_client import MINICPM_VOICES

    @_guard
    def set_voice(voice: str = "", **_kw: Any) -> dict:
        name = str(voice or "").strip().lower()
        if name not in MINICPM_VOICES:
            return {
                "ok": False,
                "error": f"Unknown voice: {voice}. Available voices: {', '.join(MINICPM_VOICES)}",
                "available": list(MINICPM_VOICES),
            }
        if not set_voice_fn(name):
            return {"ok": False, "error": "Voice control is not available right now", "available": list(MINICPM_VOICES)}
        return {
            "ok": True,
            "voice": name,
            "available": list(MINICPM_VOICES),
            "note": "Voice takes effect on the next session reconnect.",
        }

    @_guard
    def list_voices(**_kw: Any) -> dict:
        return {"ok": True, "voices": list(MINICPM_VOICES), "current": get_voice()}

    return {"set_voice": set_voice, "list_voices": list_voices}


def build_handlers(
    robot,
    camera,
    *,
    data_dir: Path = Path("data"),
    motion=None,
    play_sound=None,
    memories=None,
    faces=None,
    follower=None,
    speaker=None,
    voice=None,
    journal=None,
    gain_max: float = 8.0,
    persist_gain=None,
) -> tuple[list[dict], dict]:
    """(TOOLS, handlers) for the router. Never raises: a missing robot SDK or
    legacy package still yields a running shell with fewer tools."""
    try:
        from app.robot_tools import TOOLS, make_handlers
    except Exception as e:
        log.warning("legacy robot tools unavailable: %r", e)
        return [], {}
    handlers: dict = {}
    try:
        handlers = dict(make_handlers(robot, movement=motion))
    except Exception as e:
        log.warning("legacy robot tool construction failed: %r", e)
    handlers.update(make_vision_handlers(camera, data_dir=data_dir, faces=faces))
    # play_emotion stays legacy: it feeds emotion keyframes to
    # motion.queue_animation (the MovementManager-compatible adapter).
    handlers.update(make_motion_handlers(robot, motion, play_sound=play_sound, follower=follower))
    handlers.update(make_web_handlers())
    if speaker is not None:
        handlers.update(
            make_speaker_volume_handler(speaker, journal=journal, gain_max=gain_max, persist_gain=persist_gain)
        )
    if voice is not None:
        # voice = (get_voice, set_voice) bound to the MiniCPM client in
        # shell/__main__.py; only MiniCPM mode passes it, so the s2s stack
        # never sees these tools.
        get_voice, set_voice_fn = voice
        handlers.update(make_voice_handlers(get_voice=get_voice, set_voice_fn=set_voice_fn))
    tools = list(TOOLS)
    if memories is not None:
        # shell-native memory replaces the legacy `remember` (it needed the
        # old agent object and answered "Agent not available" here)
        from .memories import MEMORY_TOOLS, make_memory_handlers

        names = {t["function"]["name"] for t in MEMORY_TOOLS}
        tools = [t for t in tools if t.get("function", {}).get("name") not in names] + MEMORY_TOOLS
        handlers.update(make_memory_handlers(memories))
    # play_emotion is shell-native now - it was the last tool still leaning on
    # app/emotion_loader.py and the legacy MovementManager keyframe type. Same replacement dance
    # as the memory tools: drop the legacy schema, add ours, and keep exactly ONE definition of
    # the name in the array. Two entries for one tool means the service picks whichever it feels
    # like, and the two descriptions disagree about the vocabulary.
    from .motion import emotes as _emotes

    names = {t["function"]["name"] for t in _emotes.EMOTE_TOOLS}
    tools = [t for t in tools if t.get("function", {}).get("name") not in names] + _emotes.EMOTE_TOOLS
    # Same replacement dance for `dance`, which has no legacy schema to drop - it is purely
    # additive, and `make_motion_handlers` already supplies the handler above.
    from .motion import dances as _dances

    dance_names = {t["function"]["name"] for t in _dances.DANCE_TOOLS}
    tools = [t for t in tools if t.get("function", {}).get("name") not in dance_names] + _dances.DANCE_TOOLS
    if follower is not None:
        follow_names = {t["function"]["name"] for t in FOLLOW_TOOL_SCHEMAS}
        tools = [t for t in tools if t.get("function", {}).get("name") not in follow_names] + FOLLOW_TOOL_SCHEMAS
    turn_names = {t["function"]["name"] for t in TURN_TOOL_SCHEMAS}
    tools = [t for t in tools if t.get("function", {}).get("name") not in turn_names] + TURN_TOOL_SCHEMAS
    tools = [t for t in tools if t.get("function", {}).get("name") != "get_weather"] + [WEATHER_TOOL_SCHEMA]
    tools = [t for t in tools if t.get("function", {}).get("name") != "browse_page"] + [BROWSE_TOOL_SCHEMA]
    if voice is not None:
        voice_names = {t["function"]["name"] for t in VOICE_TOOL_SCHEMAS}
        tools = [t for t in tools if t.get("function", {}).get("name") not in voice_names] + VOICE_TOOL_SCHEMAS
    return tools, handlers
