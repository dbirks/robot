"""Native full-duplex WebSocket client for MiniCPM-o 5.5 (llama.cpp-omni).

Implements the ``map.realtime`` protocol (NOT OpenAI Realtime) verified against
llama.cpp-omni ``0f7114f`` and MiniCPM-o-Demo ``d793664`` (issue #53):

- Connects to ``/v1/realtime?mode=audio|omni&model=...`` with subprotocol
  ``map.realtime`` and optional ``Authorization: Bearer <token>`` header.
- Sends ``session.init`` and waits for ``session.created`` before streaming
  any media.
- Native FC mode (``fc_duplex: true``) sends OpenAI-nested tool schemas under
  ``system.tools`` and system text under ``system.segments``; plain duplex mode
  (``fc_duplex: false``) uses ``system_prompt``.
- Accumulates 16 kHz mono int16 mic PCM into exact 16,000-sample (1.0 s)
  base64 float32 LE ``input.append`` units with monotonic ``input_id``.
- In ``omni`` mode, attaches one JPEG frame per unit from the shared camera
  owner (no frames are ever written to disk). Falls back cleanly to ``audio``
  mode when no camera frame is available so the server never rejects the
  session with ``input_mode_error``.
- Receives 24 kHz mono float32 LE audio, resamples to ``speaker.rate``, and
  enqueues generation-tagged int16 PCM onto the single ``SpeakerOwner``.
- Dispatches ``response.tool_call.done`` asynchronously through ``ToolRouter``
  (deduped per session + ``tool_call_id``) and replies with
  ``input.tool_result`` without blocking the A/V stream.

Hardware-free and import-light: ``cv2``, ``scipy``, and ``websockets`` are
imported lazily at call time so unit tests run with fakes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from collections.abc import Callable
from math import gcd
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np

from .. import journal as J
from ..conversation import normalize_utterance
from ..tools import TOOL_TIMEOUT_S
from .client import ORIGIN_USER, TIMEOUT_MESSAGE

log = logging.getLogger("shell.realtime.minicpm")

SUBPROTOCOL = "map.realtime"
DEFAULT_INPUT_RATE = 16000
DEFAULT_UNIT_SAMPLES = 16000  # exactly 1.0 s at 16 kHz
DEFAULT_OUTPUT_RATE = 24000
DEFAULT_MAX_FRAME_W = 640
DEFAULT_MAX_FRAME_H = 480
DEFAULT_JPEG_QUALITY = 75
DEFAULT_MAX_BUFFER_SECONDS = 3.0  # bound mic backlog so live audio stays fresh
# Voices installed on the MiniCPM bridge (SGLang-Omni :8066; see the
# minicpm_o5_5_sglang.yaml comment). "default" = the checkpoint's bundled
# reference audio. New bridge voices land here when the other agent installs
# them; list_voices reports this list, set_voice validates against it.
MINICPM_VOICES: tuple[str, ...] = ("default", "hayley", "little-my-90s", "hayley-parent-trap")
DEFAULT_VOICE = "hayley"
DEFAULT_CAMERA_STALE_S = 10.0
DEFAULT_CAMERA_PROBE_S = 1.5
MAX_SEEN_TOOL_CALLS = 512
# SGLang-Omni's map.realtime bridge rejects input.tool_result payloads whose
# content exceeds 3,000 characters ("function call output exceeds 3000 characters").
MAX_TOOL_RESULT_CHARS = 2800
DEFAULT_TOOL_REPEAT_LIMIT = 4
DEFAULT_TOOL_REPEAT_WINDOW_S = 8.0
DEFAULT_TOOL_BURST_LIMIT = 8
DEFAULT_TOOL_BURST_WINDOW_S = 10.0
DEFAULT_PHRASE_REPEAT_LIMIT = 3
DEFAULT_PHRASE_REPEAT_WINDOW_S = 60.0
UTTERANCE_GAP_S = 3.0
UTTERANCE_MAX_WORDS = 24


def format_tool_result_content(result: Any, *, max_chars: int = MAX_TOOL_RESULT_CHARS) -> tuple[str, int]:
    """Serialize a tool result to JSON guaranteed to fit within ``max_chars``."""
    raw = json.dumps(result, default=str)
    orig_len = len(raw)
    if orig_len <= max_chars:
        return raw, orig_len
    base: dict[str, Any] = {"truncated": True}
    if isinstance(result, dict):
        for k in ("ok", "action", "backend", "query", "url", "title", "error"):
            if k in result and isinstance(result[k], (bool, int, float, str)):
                val = result[k]
                base[k] = val[:160] if isinstance(val, str) else val
    budget = max(64, max_chars - len(json.dumps({**base, "excerpt": ""}, default=str)) - 16)
    excerpt = raw[:budget]
    while True:
        candidate = json.dumps({**base, "excerpt": excerpt + "..."}, default=str)
        if len(candidate) <= max_chars or len(excerpt) <= 16:
            return candidate[:max_chars], orig_len
        excerpt = excerpt[: max(16, len(excerpt) - max(32, len(candidate) - max_chars))]


def build_minicpm_url(base_url: str, *, mode: str, model: str = "") -> str:
    """Return ``base_url`` with ``mode=<audio|omni>`` and optional ``model``."""
    parts = urlsplit(base_url.strip())
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["mode"] = mode
    if model and "model" not in query:
        query["model"] = model
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def pcm16_to_f32le_b64(pcm: bytes) -> str:
    """Convert little-endian mono int16 PCM bytes to base64 float32 LE."""
    arr = np.frombuffer(pcm, dtype="<i2").astype("<f4") / 32768.0
    return base64.b64encode(arr.tobytes()).decode("ascii")


def f32le_b64_to_pcm16(audio_b64: str, *, src_rate: int = DEFAULT_OUTPUT_RATE, dst_rate: int = DEFAULT_INPUT_RATE):
    """Decode base64 float32 LE mono audio and resample to int16 at ``dst_rate``."""
    raw = base64.b64decode(audio_b64)
    if not raw:
        return np.zeros(0, dtype=np.int16)
    samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if samples.size == 0:
        return np.zeros(0, dtype=np.int16)
    if src_rate != dst_rate:
        from scipy.signal import resample_poly

        g = gcd(int(dst_rate), int(src_rate))
        samples = resample_poly(samples, int(dst_rate) // g, int(src_rate) // g).astype(np.float32)
    return np.clip(np.round(samples * 32767.0), -32768.0, 32767.0).astype(np.int16)


def encode_jpeg_frame(
    frame: Any,
    *,
    max_width: int = DEFAULT_MAX_FRAME_W,
    max_height: int = DEFAULT_MAX_FRAME_H,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> str | None:
    """Resize a BGR numpy frame to fit within max dimensions and base64-encode JPEG."""
    if frame is None:
        return None
    try:
        import cv2

        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return None
        scale = min(1.0, max_width / float(w), max_height / float(h))
        if scale < 1.0:
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception as e:
        log.warning("minicpm: failed to encode camera frame: %r", e)
        return None


def _openai_nested_tool(tool: dict) -> dict:
    """Keep OpenAI-nested ``{type: function, function: {...}}`` shape.

    Verified live against llama.cpp-omni ``0f7114f``: flat tool dicts fail
    session setup with ``fc_session_setup_failed``, whereas nested dicts succeed.
    """
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool
    if "name" in tool:
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {"type": "object", "properties": {}, "required": []}),
            },
        }
    return tool


def build_session_init_payload(
    *,
    instructions: str,
    input_mode: str,
    tools: list[dict],
    fc_duplex: bool = True,
    generate_audio: bool = True,
    voice: str = "",
    sliding_window_mode: str = "kv_surgery",
    context_max_units: int = 120,
    text_sink: int = 512,
    text_sliding_window: int = 4096,
) -> dict[str, Any]:
    """Build the ``session.init`` payload for MiniCPM-o 5.5.

    In native FC mode, ``llama.cpp-omni`` defaults ``sliding_window_mode`` to
    ``"off"`` and only accepts ``"off"`` or ``"kv_surgery"`` (``ws_handler.cpp``
    lines 616-625). Sending ``"kv_surgery"`` prevents the 16K KV cache from
    filling up and closing the session with ``context_full``.
    """
    if not fc_duplex:
        payload: dict[str, Any] = {
            "mode": "full_duplex",
            "input_mode": input_mode,
            "system_prompt": instructions,
        }
        if voice:
            payload["voice"] = voice
        if sliding_window_mode:
            payload["config"] = {"sliding_window_mode": sliding_window_mode}
        return payload
    system: dict[str, Any] = {
        "segments": [{"kind": "text", "text": instructions}],
    }
    if tools:
        system["tools"] = [_openai_nested_tool(t) for t in tools]
    payload = {
        "mode": "full_duplex",
        "fc_duplex": True,
        "generate_audio": bool(generate_audio),
        "input_mode": input_mode,
        "system": system,
    }
    if voice:
        payload["voice"] = voice
    if sliding_window_mode == "kv_surgery":
        payload["config"] = {
            "sliding_window_mode": "kv_surgery",
            "context_max_units": int(context_max_units),
            "text_sink": int(text_sink),
            "text_sliding_window": int(text_sliding_window),
        }
    elif sliding_window_mode == "off":
        payload["config"] = {"sliding_window_mode": "off"}
    return payload


def _extract_steps_text(ev: dict) -> str:
    steps = ev.get("steps")
    if isinstance(steps, list):
        parts = [str(s.get("text", "")) for s in steps if isinstance(s, dict) and s.get("kind") == "text"]
        return "".join(parts)
    return ""


def _parse_tool_args(raw_args: Any) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class MiniCpmSlotBusy(RuntimeError):
    """The single MiniCPM-o realtime slot is currently occupied."""


class MiniCpmRealtimeClient:
    """Native MiniCPM-o 5.5 full-duplex WebSocket client for ``shell/``."""

    def __init__(
        self,
        url: str,
        *,
        instructions: str | Callable[[], str],
        tools: list[dict],
        tool_router,
        speaker,
        journal,
        model: str = "minicpm-o-5-5",
        voice: str = DEFAULT_VOICE,
        api_key_env: str = "LLMC_API_KEY",
        fc_duplex: bool = True,
        generate_audio: bool = True,
        camera=None,
        use_camera: bool = True,
        input_rate: int = DEFAULT_INPUT_RATE,
        unit_samples: int = DEFAULT_UNIT_SAMPLES,
        output_rate: int = DEFAULT_OUTPUT_RATE,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        camera_probe_s: float = DEFAULT_CAMERA_PROBE_S,
        camera_stale_s: float = DEFAULT_CAMERA_STALE_S,
        reconnect_s: float = 2.0,
        max_reconnect_s: float = 15.0,
        busy_retry_s: float = 2.0,
        init_timeout_s: float = 25.0,
        on_speech_started: Callable[[], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_response_done: Callable[[str], None] | None = None,
        on_assistant_text: Callable[[str], None] | None = None,
        on_speech_stopped: Callable[[], None] | None = None,
        on_first_audio: Callable[[], None] | None = None,
        asleep: Callable[[], bool] | None = None,
        on_sleep_disconnect: Callable[[], Any] | None = None,
        continuity_instructions: Callable[[str], str] | None = None,
        on_repeated_speech: Callable[[str], Any] | None = None,
        max_tool_result_chars: int = MAX_TOOL_RESULT_CHARS,
        tool_repeat_limit: int = DEFAULT_TOOL_REPEAT_LIMIT,
        tool_repeat_window_s: float = DEFAULT_TOOL_REPEAT_WINDOW_S,
        tool_burst_limit: int = DEFAULT_TOOL_BURST_LIMIT,
        tool_burst_window_s: float = DEFAULT_TOOL_BURST_WINDOW_S,
        phrase_repeat_limit: int = DEFAULT_PHRASE_REPEAT_LIMIT,
        phrase_repeat_window_s: float = DEFAULT_PHRASE_REPEAT_WINDOW_S,
        connect=None,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url = url
        self.model = model
        self.voice = str(voice or DEFAULT_VOICE).strip().lower() or DEFAULT_VOICE
        if self.voice not in MINICPM_VOICES:
            log.warning("minicpm: unknown voice %r; falling back to %r", self.voice, DEFAULT_VOICE)
            self.voice = DEFAULT_VOICE
        self.api_key_env = api_key_env
        self.instructions = instructions
        self.tools = list(tools)
        self.router = tool_router
        self.speaker = speaker
        self.journal = journal
        self.fc_duplex = fc_duplex
        self.generate_audio = generate_audio
        self.camera = camera
        self.use_camera = use_camera
        self.input_rate = input_rate
        self.unit_samples = unit_samples
        self.unit_bytes = unit_samples * 2  # int16 mono
        self.output_rate = output_rate
        self.jpeg_quality = jpeg_quality
        self.camera_probe_s = camera_probe_s
        self.camera_stale_s = camera_stale_s
        self.reconnect_s = reconnect_s
        self.max_reconnect_s = max_reconnect_s
        self.busy_retry_s = busy_retry_s
        self.init_timeout_s = init_timeout_s

        self.on_speech_started = on_speech_started
        self.on_transcript = on_transcript
        self.on_response_done = on_response_done
        self.on_assistant_text = on_assistant_text
        self.on_speech_stopped = on_speech_stopped
        self.on_first_audio = on_first_audio
        self._asleep = asleep
        self._on_sleep_disconnect = on_sleep_disconnect
        self._continuity_fn = continuity_instructions
        self.on_repeated_speech = on_repeated_speech
        self.max_tool_result_chars = max_tool_result_chars
        self.tool_repeat_limit = tool_repeat_limit
        self.tool_repeat_window_s = tool_repeat_window_s
        self.tool_burst_limit = tool_burst_limit
        self.tool_burst_window_s = tool_burst_window_s
        self.phrase_repeat_limit = phrase_repeat_limit
        self.phrase_repeat_window_s = phrase_repeat_window_s
        self._connect = connect
        self._now = now

        self._loop: asyncio.AbstractEventLoop | None = None
        self._pcm_buf = bytearray()
        self._max_buf_bytes = int(self.input_rate * 2 * DEFAULT_MAX_BUFFER_SECONDS)
        self._unit_ready: asyncio.Event | None = None
        self._reset: asyncio.Event | None = None
        self._ws = None
        self._session_id = ""
        self._input_mode = "audio"
        self._input_seq = 0
        self._extra_instructions = ""
        self._origin = ORIGIN_USER
        self._drop_until = 0.0
        self._active_gen: int | None = None
        self._first_audio_sent = False
        self._spoken_text_buf: list[str] = []
        self._plain_streamed_audio = False
        self._plain_text_buf: list[str] = []
        self._seen_tool_calls: set[tuple[str, str]] = set()
        self._seen_order: list[tuple[str, str]] = []
        self._tool_tasks: set[asyncio.Task] = set()
        self._last_jpeg: str | None = None
        self._last_jpeg_t = 0.0
        self._active_turn_count = 0
        self._session_started_at = 0.0
        self._last_activity_at = 0.0
        self._recent_tool_calls: list[tuple[float, str]] = []
        self._recent_chunks: list[tuple[float, str]] = []
        self._recent_utterances: list[tuple[float, str, str]] = []
        self._utterance_parts: list[str] = []
        self._utterance_last_t = 0.0
        self._breaker_tripped = False
        self.connected = False

    def _instructions(self) -> str:
        if isinstance(self.instructions, str):
            return self.instructions
        return self.instructions()

    def _auth_headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        token = os.environ.get(self.api_key_env, "").strip()
        if not token:
            return {}
        return {"Authorization": f"Bearer {token}"}

    @property
    def response_origin(self) -> str:
        return self._origin

    @property
    def last_turn_cut_playback(self) -> bool:
        return False

    @property
    def input_mode(self) -> str:
        return self._input_mode

    @property
    def session_age_s(self) -> float:
        if not self.connected or not self._session_started_at:
            return 0.0
        return max(0.0, self._now() - self._session_started_at)

    @property
    def idle_s(self) -> float:
        if self._last_activity_at:
            return max(0.0, self._now() - self._last_activity_at)
        if self.connected and self._session_started_at:
            return max(0.0, self._now() - self._session_started_at)
        return float("inf")

    # ---- ingestion (thread-safe: called from MicOwner callback) ----

    def feed(self, pcm: bytes) -> None:
        """Queue 16 kHz mono int16 mic PCM. Safe from any thread."""
        if not pcm or self._loop is None:
            return
        try:
            self._loop.call_soon_threadsafe(self._feed_nowait, pcm)
        except RuntimeError:
            pass

    def _feed_nowait(self, pcm: bytes) -> None:
        self._pcm_buf.extend(pcm)
        if len(self._pcm_buf) > self._max_buf_bytes:
            # Drop oldest whole samples to stay aligned on int16 boundaries.
            excess = len(self._pcm_buf) - self._max_buf_bytes
            excess += excess % 2
            del self._pcm_buf[:excess]
        if self._unit_ready is not None and len(self._pcm_buf) >= self.unit_bytes:
            self._unit_ready.set()

    def insert_user_transcript(self, text: str, *, origin: str = ORIGIN_USER) -> None:
        """Best-effort, thread-safe hook for greeter/injected events.

        In FC mode, sends an ``input.standalone_event`` so the model hears the
        event on the next unit without breaking the full-duplex stream.
        """
        if not self.fc_duplex or self._ws is None or self._loop is None or not text:
            return
        self._origin = origin
        ws = self._ws
        ev = {"type": "input.standalone_event", "content": text, "event_id": f"ext_{int(self._now() * 1000)}"}
        loop = self._loop

        def _schedule() -> None:
            loop.create_task(self._safe_send(ws, ev))

        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            _schedule()
        else:
            try:
                loop.call_soon_threadsafe(_schedule)
            except RuntimeError:
                pass

    def drop_next_response(self, within_s: float = 5.0) -> None:
        self._drop_until = self._now() + within_s
        if self.speaker is not None:
            self.speaker.cancel_current()
        self._active_gen = None

    def set_voice(self, voice: str) -> bool:
        """Switch the per-session voice. Voice is a session.init field, so a
        change only takes effect on the next session: this records the new
        voice and resets the live session to reconnect with it. Thread-safe
        (tool handlers run off the loop). False = unknown voice."""
        name = str(voice or "").strip().lower()
        if name not in MINICPM_VOICES:
            return False
        if self._loop is None:
            self.voice = name
            return True

        def _do() -> None:
            self.voice = name
            if self._reset is not None:
                self._reset.set()

        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            _do()
        else:
            try:
                self._loop.call_soon_threadsafe(_do)
            except RuntimeError:
                self.voice = name
        return True

    def reset_session(self, extra_instructions: str | None = None) -> None:
        if self._loop is None:
            if extra_instructions is not None:
                self._extra_instructions = extra_instructions
            return

        def _do() -> None:
            if extra_instructions is not None:
                self._extra_instructions = extra_instructions
            self._origin = ORIGIN_USER
            self._session_started_at = self._now()
            if self._reset is not None:
                self._reset.set()

        try:
            on_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            _do()
        else:
            try:
                self._loop.call_soon_threadsafe(_do)
            except RuntimeError:
                pass

    # ---- camera ----

    async def _probe_camera_frame(self) -> str | None:
        if not self.use_camera or self.camera is None:
            return None
        latest = getattr(self.camera, "latest", None)
        if not callable(latest):
            return None
        deadline = self._now() + self.camera_probe_s
        while True:
            frame = latest()
            if frame is not None:
                encoded = encode_jpeg_frame(frame, quality=self.jpeg_quality)
                if encoded:
                    self._last_jpeg = encoded
                    self._last_jpeg_t = self._now()
                    return encoded
            if self._now() >= deadline:
                return None
            await asyncio.sleep(0.1)

    def _current_video_frame(self) -> str | None:
        """Return a JPEG frame for this omni unit, or None if camera went stale."""
        latest = getattr(self.camera, "latest", None) if self.camera is not None else None
        frame = latest() if callable(latest) else None
        now = self._now()
        if frame is not None:
            encoded = encode_jpeg_frame(frame, quality=self.jpeg_quality)
            if encoded:
                self._last_jpeg = encoded
                self._last_jpeg_t = now
                return encoded
        if self._last_jpeg is not None and (now - self._last_jpeg_t) <= self.camera_stale_s:
            return self._last_jpeg
        return None

    # ---- lifecycle ----

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._unit_ready = asyncio.Event()
        self._reset = asyncio.Event()
        delay = self.reconnect_s
        while True:
            try:
                if self._asleep is not None and self._asleep():
                    while self._asleep():
                        await asyncio.sleep(0.25)
                    if self._continuity_fn is not None:
                        note = self._continuity_fn("sleep_wake")
                        if note:
                            self._extra_instructions = note
                await self._session()
                delay = self.reconnect_s
            except asyncio.CancelledError:
                raise
            except MiniCpmSlotBusy:
                self.connected = False
                log.warning("minicpm: realtime slot busy; retrying in %.1fs", self.busy_retry_s)
                await asyncio.sleep(self.busy_retry_s)
            except Exception as e:
                self.connected = False
                log.warning("minicpm session error: %r; reconnecting in %.1fs", e, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 1.5, self.max_reconnect_s)

    def _default_connect(self, url: str):
        import websockets

        return websockets.connect(
            url,
            max_size=None,
            open_timeout=20,
            additional_headers=self._auth_headers(),
            subprotocols=[SUBPROTOCOL],
        )

    async def _session(self) -> None:
        # Drop stale pre-connection backlog before probing/connecting so fresh
        # speech spoken during the handshake is preserved.
        self._pcm_buf.clear()
        first_frame = await self._probe_camera_frame()
        mode = "omni" if first_frame is not None else "audio"
        self._input_mode = mode
        if self.use_camera and self.camera is not None and first_frame is None:
            log.info("minicpm: no camera frame available yet; starting audio-only session")
        ws_url = build_minicpm_url(self.url, mode=mode, model=self.model)
        connect = self._connect or (lambda: self._default_connect(ws_url))

        try:
            cm = connect(ws_url) if self._connect is not None else connect()
        except TypeError:
            cm = connect()

        try:
            async with cm as ws:
                await self._run_connected(ws, mode=mode, first_frame=first_frame)
        except Exception as e:
            # Handle HTTP 429 from Collective cleanly without leaking headers.
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status == 429:
                raise MiniCpmSlotBusy("collective returned HTTP 429 (slot busy)") from e
            raise

    async def _run_connected(self, ws, *, mode: str, first_frame: str | None) -> None:
        instructions = self._instructions() + self._extra_instructions
        payload = build_session_init_payload(
            instructions=instructions,
            input_mode=mode,
            tools=self.tools if self.fc_duplex else [],
            fc_duplex=self.fc_duplex,
            generate_audio=self.generate_audio,
            voice=self.voice,
        )
        await ws.send(json.dumps({"type": "session.init", "payload": payload}))

        # Wait strictly for session.created before streaming any media.
        raw = await asyncio.wait_for(ws.recv(), timeout=self.init_timeout_s)
        ev = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
        etype = ev.get("type", "")
        if etype == "session.closed":
            reason = str(ev.get("reason", "closed"))
            if reason == "server_busy":
                raise MiniCpmSlotBusy(reason)
            raise RuntimeError(f"minicpm session rejected during init: {reason}")
        if etype == "error":
            err = ev.get("error") or {}
            if err.get("code") in ("server_busy", "session_limit_reached"):
                raise MiniCpmSlotBusy(str(err))
            raise RuntimeError(f"minicpm init error: {err}")
        if etype != "session.created":
            raise RuntimeError(f"expected session.created, got {ev!r}")

        self._ws = ws
        self._session_id = str(ev.get("session_id", ""))
        self._input_seq = 0
        self._active_gen = None
        self._first_audio_sent = False
        self._spoken_text_buf.clear()
        self._plain_streamed_audio = False
        self._plain_text_buf.clear()
        now = self._now()
        self._session_started_at = now
        self._last_activity_at = now
        self._recent_tool_calls.clear()
        self._recent_chunks.clear()
        self._recent_utterances.clear()
        self._utterance_parts.clear()
        self._utterance_last_t = 0.0
        self._breaker_tripped = False
        self.connected = True
        log.info(
            "minicpm connected: session=%s mode=%s fc=%s tools=%d",
            self._session_id,
            mode,
            self.fc_duplex,
            len(self.tools) if self.fc_duplex else 0,
        )
        self.journal.write(
            "realtime.connected",
            backend="minicpm-o-5.5",
            session_id=self._session_id,
            mode=mode,
            voice=self.voice,
            fc_duplex=self.fc_duplex,
            tool_count=len(self.tools) if self.fc_duplex else 0,
        )

        sender = asyncio.create_task(self._sender(ws, mode=mode, first_frame=first_frame), name="mcpm-sender")
        receiver = asyncio.create_task(self._receiver(ws), name="mcpm-receiver")
        if self._reset is not None:
            self._reset.clear()
        resetter = asyncio.create_task(self._reset.wait() if self._reset else asyncio.Event().wait(), name="mcpm-reset")
        sleeper = asyncio.create_task(self._wait_for_sleep(), name="mcpm-sleep")
        try:
            done, _ = await asyncio.wait(
                {sender, receiver, resetter, sleeper},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in done:
                if t not in (resetter, sleeper) and not t.cancelled() and t.exception():
                    raise RuntimeError(f"{t.get_name()} failed") from t.exception()
            if resetter in done:
                log.info("minicpm: resetting session")
                self.journal.write("realtime.session_reset", backend="minicpm-o-5.5")
            elif sleeper in done:
                log.info("minicpm: closing session while asleep")
                self.journal.write(
                    "realtime.sleep_pause",
                    backend="minicpm-o-5.5",
                    session_id=self._session_id,
                )
                if self._on_sleep_disconnect is not None:
                    self._on_sleep_disconnect()
        finally:
            await self._safe_send(ws, {"type": "session.close"})
            for task in (sender, receiver, resetter, sleeper):
                task.cancel()
            for task in list(self._tool_tasks):
                task.cancel()
            self._tool_tasks.clear()
            self._ws = None
            self.connected = False
            self._active_gen = None
            if self.speaker is not None:
                self.speaker.cancel_current()

    async def _sender(self, ws, *, mode: str, first_frame: str | None) -> None:
        used_first = False
        while True:
            while len(self._pcm_buf) < self.unit_bytes:
                if self._unit_ready is None:
                    await asyncio.sleep(0.05)
                    continue
                self._unit_ready.clear()
                if len(self._pcm_buf) >= self.unit_bytes:
                    break
                await self._unit_ready.wait()
            chunk = bytes(self._pcm_buf[: self.unit_bytes])
            del self._pcm_buf[: self.unit_bytes]

            inp: dict[str, Any] = {
                "input_id": f"input_{self._input_seq:06d}",
                "audio": pcm16_to_f32le_b64(chunk),
            }
            self._input_seq += 1
            if mode == "omni":
                if not used_first and first_frame is not None:
                    frame_b64 = first_frame
                    used_first = True
                else:
                    frame_b64 = self._current_video_frame()
                if frame_b64 is None:
                    log.warning("minicpm: camera went stale in omni mode; resetting to audio fallback")
                    self.journal.write("realtime.camera_stale", backend="minicpm-o-5.5")
                    if self._reset is not None:
                        self._reset.set()
                    return
                inp["video_frames"] = [frame_b64]
            await ws.send(json.dumps({"type": "input.append", "input": inp}))

    async def _receiver(self, ws) -> None:
        async for raw in ws:
            try:
                ev = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            keep_open = await self.handle_event(ev, ws=ws)
            if keep_open is False:
                return

    async def _wait_for_sleep(self) -> None:
        if self._asleep is None:
            await asyncio.Event().wait()
            return
        while True:
            if self._asleep():
                deadline = self._now() + 1.5
                while self._tool_tasks and self._now() < deadline:
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.35)
                if self._asleep():
                    return
            await asyncio.sleep(0.2)

    async def _safe_send(self, ws, msg: dict) -> None:
        try:
            await ws.send(json.dumps(msg))
        except Exception:
            pass

    # ---- event handling (unit-testable with fake ws) ----

    def _enqueue_audio(self, audio_b64: str, sample_rate: int | None = None) -> bool:
        if not audio_b64 or self.speaker is None:
            return False
        if self._drop_until and self._now() < self._drop_until:
            return False
        if self._active_gen is None:
            self._active_gen = self.speaker.begin_generation()
            self._first_audio_sent = False
            self.journal.write(J.RESPONSE_CREATED, backend="minicpm-o-5.5", generation=self._active_gen)
        dst_rate = int(getattr(self.speaker, "rate", self.input_rate))
        src_rate = int(sample_rate or self.output_rate)
        pcm16 = f32le_b64_to_pcm16(audio_b64, src_rate=src_rate, dst_rate=dst_rate)
        if pcm16.size == 0:
            return False
        ok = self.speaker.enqueue(self._active_gen, "tts", pcm16)
        if ok:
            self._last_activity_at = self._now()
        if ok and not self._first_audio_sent:
            self._first_audio_sent = True
            peak = float(np.max(np.abs(pcm16))) / 32768.0
            rms = float(np.sqrt(np.mean((pcm16.astype(np.float32) / 32768.0) ** 2)))
            log.info("minicpm audio first chunk: peak=%.3f rms=%.3f", peak, rms)
            self.journal.write(
                J.RESPONSE_FIRST_AUDIO,
                backend="minicpm-o-5.5",
                generation=self._active_gen,
                peak=round(peak, 4),
                rms=round(rms, 4),
            )
            if self.on_first_audio:
                self.on_first_audio()
        return ok

    def _trip_circuit_breaker(self, *, kind: str, detail: str, count: int) -> None:
        if self._breaker_tripped:
            return
        self._breaker_tripped = True
        log.warning("minicpm circuit breaker (%s): %r (x%d); rotating session", kind, detail, count)
        self.journal.write(
            "realtime.circuit_breaker",
            backend="minicpm-o-5.5",
            session_id=self._session_id,
            kind=kind,
            detail=detail,
            count=count,
        )
        self.drop_next_response(within_s=2.5)
        note = self._continuity_fn(f"circuit_breaker:{kind}") if self._continuity_fn is not None else None
        self.reset_session(note)

    def _check_tool_loop(self, name: str, args: dict) -> bool:
        now = self._now()
        self._last_activity_at = now
        horizon = max(self.tool_repeat_window_s, self.tool_burst_window_s)
        self._recent_tool_calls = [(t, s) for t, s in self._recent_tool_calls if now - t <= horizon]
        sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
        self._recent_tool_calls.append((now, sig))
        same_count = sum(1 for t, s in self._recent_tool_calls if now - t <= self.tool_repeat_window_s and s == sig)
        if same_count >= self.tool_repeat_limit:
            self._trip_circuit_breaker(kind="tool_loop", detail=name, count=same_count)
            return True
        burst_count = sum(1 for t, _ in self._recent_tool_calls if now - t <= self.tool_burst_window_s)
        if burst_count >= self.tool_burst_limit:
            self._trip_circuit_breaker(kind="tool_burst", detail=name, count=burst_count)
            return True
        return False

    def _check_completed_utterance(self, utterance: str, now: float) -> bool:
        norm = normalize_utterance(utterance)
        if len(norm.split()) < 3 or len(norm) < 12:
            return False
        self._recent_utterances = [
            (t, n, raw) for t, n, raw in self._recent_utterances if now - t <= self.phrase_repeat_window_s
        ]
        self._recent_utterances.append((now, norm, utterance))
        tail = self._recent_utterances[-self.phrase_repeat_limit :]
        consecutive = len(tail) >= self.phrase_repeat_limit and all(n == norm for _, n, _ in tail)
        window_hits = sum(1 for _, n, _ in self._recent_utterances[-5:] if n == norm)
        if consecutive or window_hits >= self.phrase_repeat_limit:
            if self.on_repeated_speech is not None:
                self.on_repeated_speech(utterance)
            self._trip_circuit_breaker(kind="speech_loop", detail=utterance[:160], count=max(len(tail), window_hits))
            return True
        return False

    def _record_spoken_text(self, text: str) -> bool:
        clean = " ".join(text.strip().split())
        if not clean:
            return False
        now = self._now()
        self._last_activity_at = now

        chunk_norm = normalize_utterance(clean)
        if len(chunk_norm.split()) >= 3 and len(chunk_norm) >= 12:
            self._recent_chunks = [(t, n) for t, n in self._recent_chunks if now - t <= 15.0]
            self._recent_chunks.append((now, chunk_norm))
            tail = self._recent_chunks[-self.phrase_repeat_limit :]
            if len(tail) >= self.phrase_repeat_limit and all(n == chunk_norm for _, n in tail):
                if self.on_repeated_speech is not None:
                    self.on_repeated_speech(clean)
                self._trip_circuit_breaker(kind="speech_loop", detail=clean[:160], count=self.phrase_repeat_limit)
                return True

        if self._utterance_parts and (now - self._utterance_last_t) > UTTERANCE_GAP_S:
            prior = " ".join(self._utterance_parts)
            self._utterance_parts.clear()
            if self._check_completed_utterance(prior, now):
                return True

        self._utterance_parts.append(clean)
        self._utterance_last_t = now
        stripped = clean.rstrip("\"'”) ")
        n_words = sum(len(p.split()) for p in self._utterance_parts)
        if stripped.endswith((".", "!", "?")) or n_words >= UTTERANCE_MAX_WORDS:
            utterance = " ".join(self._utterance_parts)
            self._utterance_parts.clear()
            if self._check_completed_utterance(utterance, now):
                return True
        return False

    def _finish_spoken_turn(self, text: str, *, reason: str) -> None:
        clean = text.strip()
        if clean:
            self.journal.write(J.RESPONSE_TRANSCRIPT_FINAL, text=clean, reason=reason, backend="minicpm-o-5.5")
            if self.on_assistant_text:
                self.on_assistant_text(clean)
            self._record_spoken_text(clean)
        self.journal.write(J.RESPONSE_COMPLETED, status="completed", reason=reason, backend="minicpm-o-5.5")
        if self.on_response_done:
            self.on_response_done("completed")
        self._active_gen = None
        self._first_audio_sent = False
        self._spoken_text_buf.clear()

    def _remember_tool_call(self, session_id: str, call_id: str) -> bool:
        """Return True if this (session_id, call_id) is new, False if duplicate."""
        key = (session_id, call_id)
        if key in self._seen_tool_calls:
            return False
        self._seen_tool_calls.add(key)
        self._seen_order.append(key)
        if len(self._seen_order) > MAX_SEEN_TOOL_CALLS:
            old = self._seen_order.pop(0)
            self._seen_tool_calls.discard(old)
        return True

    async def handle_event(self, ev: dict, *, ws=None) -> bool:
        """Handle one server event. Returns False when the session is closed."""
        t = str(ev.get("type", ""))
        sock = ws if ws is not None else self._ws

        # ---- Native FC events ----
        if t == "response.unit.started":
            return True

        if t == "response.spoken.delta":
            audio_b64 = ev.get("audio")
            if isinstance(audio_b64, str) and audio_b64:
                sr = ev.get("sample_rate")
                self._enqueue_audio(audio_b64, int(sr) if isinstance(sr, (int, float)) else None)
            step_text = _extract_steps_text(ev)
            if step_text:
                self._spoken_text_buf.append(step_text)
            return True

        if t == "response.spoken.end":
            reason = str(ev.get("reason", ""))
            # On turn_eos the server sends full_text both in a final delta and here.
            full_text = str(ev.get("full_text") or "") or "".join(self._spoken_text_buf)
            if reason == "turn_eos":
                self._finish_spoken_turn(full_text, reason=reason)
            elif reason == "listen":
                # Normal end of a spoken chunk when yielding to user; do NOT
                # cancel queued audio so the tail syllable plays cleanly.
                if full_text.strip():
                    if self.on_assistant_text:
                        self.journal.write(
                            J.RESPONSE_TRANSCRIPT_FINAL,
                            text=full_text.strip(),
                            reason=reason,
                            backend="minicpm-o-5.5",
                        )
                        self.on_assistant_text(full_text.strip())
                    self._record_spoken_text(full_text.strip())
                self._spoken_text_buf.clear()
                self._active_gen = None
                self._first_audio_sent = False
            else:
                self._spoken_text_buf.clear()
                self._active_gen = None
                self._first_audio_sent = False
            return True

        if t == "response.tool_call.done":
            call_id = str(ev.get("tool_call_id") or "")
            if ev.get("error"):
                self.journal.write(J.TOOL_FAILED, tool="?", call_id=call_id, error=str(ev.get("error")))
                return True
            call = ev.get("call") or {}
            if not call_id:
                call_id = str(call.get("id") or "")
            name = str(call.get("name") or "")
            args = _parse_tool_args(call.get("arguments"))
            if not call_id or not name:
                self.journal.write(J.TOOL_FAILED, tool=name or "?", call_id=call_id, error="missing tool call fields")
                return True
            if not self._remember_tool_call(self._session_id, call_id):
                self.journal.write("tool.duplicate_ignored", tool=name, call_id=call_id)
                return True
            if self._check_tool_loop(name, args):
                return True
            task = asyncio.create_task(
                self._run_and_reply_tool(self._session_id, sock, call_id, name, args),
                name=f"mcpm-tool-{name}",
            )
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)
            return True

        if t == "response.unit.committed":
            return True

        if t == "response.warning":
            log.warning("minicpm warning: code=%s msg=%s", ev.get("code", ""), ev.get("message", ""))
            self.journal.write("realtime.warning", code=ev.get("code", ""), message=str(ev.get("message", ""))[:200])
            return True

        # ---- Plain full-duplex events (fc_duplex=false A/B path) ----
        if t == "response.output.delta":
            kind = str(ev.get("kind", ""))
            audio_b64 = ev.get("audio")
            if isinstance(audio_b64, str) and audio_b64:
                self._plain_streamed_audio = True
                sr = ev.get("sample_rate")
                self._enqueue_audio(audio_b64, int(sr) if isinstance(sr, (int, float)) else None)
            text = ev.get("delta") if isinstance(ev.get("delta"), str) else ev.get("text")
            if isinstance(text, str) and text and kind != "listen":
                self._plain_text_buf.append(text)
            return True

        if t == "response.done":
            audio_b64 = ev.get("audio")
            streamed = self._plain_streamed_audio
            has_inline_audio = isinstance(audio_b64, str) and bool(audio_b64)
            # Avoid replaying cumulative audio when deltas already streamed it.
            if not streamed and has_inline_audio:
                sr = ev.get("sample_rate")
                self._enqueue_audio(audio_b64, int(sr) if isinstance(sr, (int, float)) else None)
            ev_text = ev.get("text")
            text = ev_text if isinstance(ev_text, str) and ev_text else "".join(self._plain_text_buf)
            self._plain_streamed_audio = False
            self._plain_text_buf.clear()
            if text.strip() or streamed or has_inline_audio or self._active_gen is not None:
                self._finish_spoken_turn(text, reason="done")
            return True

        if t == "session.closed":
            reason = str(ev.get("reason", ""))
            log.info("minicpm session closed: reason=%s", reason)
            self.journal.write("realtime.closed", backend="minicpm-o-5.5", reason=reason)
            return False

        if t == "error":
            log.error("minicpm server error: %s", ev.get("error"))
            self.journal.write("realtime.error", backend="minicpm-o-5.5", error=ev.get("error"))
            return True

        return True

    async def _run_and_reply_tool(self, session_id: str, ws, call_id: str, name: str, args: dict) -> None:
        try:
            fn = getattr(self.router, "timeout_for", None)
            timeout = float(fn(name)) if callable(fn) else TOOL_TIMEOUT_S
        except (TypeError, ValueError):
            timeout = TOOL_TIMEOUT_S
        try:
            result = await asyncio.wait_for(asyncio.to_thread(self.router.execute, name, args), timeout)
        except asyncio.TimeoutError:
            result = {"ok": False, "error": TIMEOUT_MESSAGE.format(name=name)}
            self.journal.write("tool.timeout", tool=name, seconds=timeout)
        except asyncio.CancelledError:
            return
        except Exception as e:
            result = {"ok": False, "error": str(e)}

        # Drop stale results if the session rotated or closed while the tool ran.
        if ws is None or self._ws is not ws or self._session_id != session_id:
            self.journal.write("tool.result_dropped_stale", tool=name, call_id=call_id)
            return

        content, orig_len = format_tool_result_content(result, max_chars=self.max_tool_result_chars)
        if orig_len > len(content):
            self.journal.write(
                "tool.result_truncated",
                tool=name,
                call_id=call_id,
                original_chars=orig_len,
                sent_chars=len(content),
            )
        payload = {
            "type": "input.tool_result",
            "tool_call_id": call_id,
            "content": content,
        }
        try:
            await ws.send(json.dumps(payload))
        except Exception as e:
            log.warning("minicpm: failed sending tool_result for %s: %r", name, e)
