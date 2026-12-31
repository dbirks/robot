"""Hardware-free unit tests for MiniCPM-o 5.5 native full-duplex client."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import numpy as np

from shell.realtime.minicpm_client import (
    MiniCpmRealtimeClient,
    MiniCpmSlotBusy,
    build_minicpm_url,
    build_session_init_payload,
    encode_jpeg_frame,
    f32le_b64_to_pcm16,
    pcm16_to_f32le_b64,
)


class FakeWS:
    def __init__(self, incoming=None):
        self.sent: list[dict] = []
        self._incoming = asyncio.Queue()
        for item in incoming or []:
            self._incoming.put_nowait(item if isinstance(item, str) else json.dumps(item))

    def push(self, ev: dict) -> None:
        self._incoming.put_nowait(json.dumps(ev))

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        return await self._incoming.get()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


class FakeCamera:
    def __init__(self, frame=None):
        self._frame = frame

    def latest(self):
        return self._frame


class FakeRouter:
    def __init__(self, result=None, delay_s: float = 0.0):
        self.calls: list[tuple[str, dict]] = []
        self.result = result if result is not None else {"ok": True, "value": 42}
        self.delay_s = delay_s

    def timeout_for(self, name: str) -> float:
        return 5.0

    def execute(self, name: str, args: dict) -> dict:
        self.calls.append((name, args))
        if self.delay_s:
            time.sleep(self.delay_s)
        return self.result


def test_build_minicpm_url_sets_mode_and_model():
    u = build_minicpm_url("wss://host.example/v1/realtime", mode="omni", model="minicpm-o-5-5")
    assert "mode=omni" in u
    assert "model=minicpm-o-5-5" in u

    u2 = build_minicpm_url("wss://host.example/v1/realtime?model=custom&foo=1", mode="audio", model="ignored")
    assert "mode=audio" in u2
    assert "model=custom" in u2
    assert "foo=1" in u2


def test_pcm16_f32le_roundtrip_and_resample():
    t = np.arange(16000, dtype=np.float32) / 16000.0
    src = (np.sin(2 * np.pi * 440.0 * t) * 16000.0).astype("<i2")
    b64 = pcm16_to_f32le_b64(src.tobytes())
    raw = base64.b64decode(b64)
    assert len(raw) == 16000 * 4
    f32 = np.frombuffer(raw, dtype="<f4")
    assert np.max(np.abs(f32)) < 0.6

    # 24 kHz float32 -> 16 kHz int16 (2:3 exact ratio)
    f24 = (np.sin(2 * np.pi * 440.0 * np.arange(24000, dtype=np.float32) / 24000.0) * 0.5).astype("<f4")
    out16 = f32le_b64_to_pcm16(base64.b64encode(f24.tobytes()).decode("ascii"), src_rate=24000, dst_rate=16000)
    assert out16.dtype == np.int16
    assert out16.size == 16000
    assert np.max(np.abs(out16)) > 10000


def test_session_init_payload_fc_vs_plain():
    tool = {
        "type": "function",
        "function": {
            "name": "peekaboo",
            "description": "Play peekaboo",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    fc = build_session_init_payload(instructions="Hi Reachy", input_mode="omni", tools=[tool], fc_duplex=True)
    assert fc["mode"] == "full_duplex"
    assert fc["fc_duplex"] is True
    assert fc["generate_audio"] is True
    assert fc["input_mode"] == "omni"
    assert fc["system"]["segments"] == [{"kind": "text", "text": "Hi Reachy"}]
    assert fc["system"]["tools"] == [tool]
    assert fc["config"]["sliding_window_mode"] == "kv_surgery"
    assert fc["config"]["context_max_units"] == 120

    plain = build_session_init_payload(instructions="Hi", input_mode="audio", tools=[tool], fc_duplex=False)
    assert plain["mode"] == "full_duplex"
    assert plain["input_mode"] == "audio"
    assert plain["system_prompt"] == "Hi"
    assert "fc_duplex" not in plain


def test_encode_jpeg_frame_scales_down_and_handles_none():
    assert encode_jpeg_frame(None) is None
    big = np.zeros((720, 1280, 3), dtype=np.uint8)
    big[:, :] = (40, 120, 200)
    b64 = encode_jpeg_frame(big, max_width=640, max_height=480, quality=70)
    assert b64 is not None
    data = base64.b64decode(b64)
    assert data[:2] == b"\xff\xd8"  # JPEG SOI marker


def test_fc_spoken_events_stream_and_do_not_cancel_on_listen(journal, speaker):
    assistant_texts: list[str] = []
    done_statuses: list[str] = []
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
        on_assistant_text=assistant_texts.append,
        on_response_done=done_statuses.append,
    )
    f24 = (np.ones(2400, dtype="<f4") * 0.1).tobytes()
    b64 = base64.b64encode(f24).decode("ascii")

    async def run():
        await c.handle_event({"type": "response.spoken.delta", "unit_index": 0, "audio": b64, "sample_rate": 24000})
        await c.handle_event(
            {"type": "response.spoken.delta", "unit_index": 0, "steps": [{"kind": "text", "text": "Hey there."}]}
        )
        # listen yields without flushing queued TTS audio
        await c.handle_event({"type": "response.spoken.end", "unit_index": 0, "reason": "listen"})
        assert speaker.pending() == 1
        assert assistant_texts == ["Hey there."]
        assert done_statuses == []

        # turn_eos completes turn without duplicating text already sent in delta
        await c.handle_event({"type": "response.spoken.delta", "unit_index": 1, "audio": b64, "sample_rate": 24000})
        await c.handle_event(
            {"type": "response.spoken.delta", "unit_index": 1, "steps": [{"kind": "text", "text": "All done!"}]}
        )
        await c.handle_event(
            {"type": "response.spoken.end", "unit_index": 1, "reason": "turn_eos", "full_text": "All done!"}
        )
        assert speaker.pending() == 2
        assert assistant_texts == ["Hey there.", "All done!"]
        assert done_statuses == ["completed"]

    asyncio.run(run())


def test_plain_response_done_skips_cumulative_audio_after_deltas(journal, speaker):
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
        fc_duplex=False,
    )
    b64 = base64.b64encode((np.ones(2400, dtype="<f4") * 0.1).tobytes()).decode("ascii")

    async def run():
        await c.handle_event({"type": "response.output.delta", "kind": "audio", "audio": b64})
        assert speaker.pending() == 1
        await c.handle_event({"type": "response.done", "text": "Hi", "audio": b64})
        assert speaker.pending() == 1  # cumulative audio skipped!

        # Without streaming deltas, response.done audio IS played.
        await c.handle_event({"type": "response.done", "text": "Again", "audio": b64})
        assert speaker.pending() == 2

    asyncio.run(run())


def test_tool_call_dispatches_dedupes_and_replies(journal, speaker):
    router = FakeRouter(result={"ok": True, "action": "nod"})
    ws = FakeWS()
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=router,
        speaker=speaker,
        journal=journal,
    )
    c._ws = ws
    c._session_id = "sess1"

    async def run():
        ev = {
            "type": "response.tool_call.done",
            "tool_call_id": "tc_1",
            "unit_index": 2,
            "call": {"name": "nod", "arguments": {}},
        }
        await c.handle_event(ev, ws=ws)
        await c.handle_event(ev, ws=ws)  # duplicate must be ignored
        await asyncio.gather(*list(c._tool_tasks))

    asyncio.run(run())
    assert router.calls == [("nod", {})]
    assert len(ws.sent) == 1
    assert ws.sent[0]["type"] == "input.tool_result"
    assert ws.sent[0]["tool_call_id"] == "tc_1"
    assert json.loads(ws.sent[0]["content"]) == {"ok": True, "action": "nod"}


def test_stale_tool_result_dropped_after_session_change(journal, speaker):
    router = FakeRouter(result={"ok": True}, delay_s=0.05)
    ws = FakeWS()
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=router,
        speaker=speaker,
        journal=journal,
    )
    c._ws = ws
    c._session_id = "sess_old"

    async def run():
        await c.handle_event(
            {
                "type": "response.tool_call.done",
                "tool_call_id": "tc_stale",
                "call": {"name": "nod", "arguments": {}},
            },
            ws=ws,
        )
        # Rotate session while tool is still running.
        c._session_id = "sess_new"
        await asyncio.gather(*list(c._tool_tasks))

    asyncio.run(run())
    assert ws.sent == []


def test_sender_paces_exact_16k_units_and_camera_fallback(journal, speaker):
    ws = FakeWS([{"type": "session.created", "session_id": "s1"}])

    async def run():
        c = MiniCpmRealtimeClient(
            "ws://fake/v1/realtime",
            instructions="test",
            tools=[],
            tool_router=FakeRouter(),
            speaker=speaker,
            journal=journal,
            camera=FakeCamera(None),  # no frame -> audio fallback
            use_camera=True,
            camera_probe_s=0.05,
        )
        c._loop = asyncio.get_running_loop()
        c._unit_ready = asyncio.Event()
        c._reset = asyncio.Event()
        # No camera frame available -> probe returns None -> audio fallback.
        assert await c._probe_camera_frame() is None

        task = asyncio.create_task(c._run_connected(ws, mode="audio", first_frame=None))
        await asyncio.sleep(0.05)
        assert c.connected is True
        # Feed 1.25 s of PCM; sender must emit exactly 1 unit of 16,000 float32 samples.
        c._feed_nowait(bytes(int(16000 * 1.25) * 2))
        await asyncio.sleep(0.05)
        ws.push({"type": "session.closed", "reason": "client_closed"})
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(run())
    assert ws.sent[0]["type"] == "session.init"
    appends = [m for m in ws.sent if m["type"] == "input.append"]
    assert len(appends) == 1
    assert appends[0]["input"]["input_id"] == "input_000000"
    assert "video_frames" not in appends[0]["input"]
    assert len(base64.b64decode(appends[0]["input"]["audio"])) == 16000 * 4


def test_server_busy_raises_slot_busy(journal, speaker):
    ws = FakeWS([{"type": "session.closed", "reason": "server_busy"}])
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
    )

    async def run():
        await c._run_connected(ws, mode="audio", first_frame=None)

    try:
        asyncio.run(run())
    except MiniCpmSlotBusy:
        return
    raise AssertionError("expected MiniCpmSlotBusy")


def test_drop_next_response_cancels_and_drops_audio(journal, speaker):
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
    )
    b64 = base64.b64encode((np.ones(2400, dtype="<f4") * 0.1).tobytes()).decode("ascii")
    c.drop_next_response(within_s=10.0)

    async def run():
        await c.handle_event({"type": "response.spoken.delta", "unit_index": 0, "audio": b64})

    asyncio.run(run())
    assert speaker.pending() == 0


def test_session_init_payload_carries_voice_fc_and_plain():
    fc = build_session_init_payload(instructions="Hi", input_mode="audio", tools=[], fc_duplex=True, voice="hayley")
    assert fc["voice"] == "hayley"
    plain = build_session_init_payload(
        instructions="Hi", input_mode="audio", tools=[], fc_duplex=False, voice="little-my-90s"
    )
    assert plain["voice"] == "little-my-90s"
    omitted = build_session_init_payload(instructions="Hi", input_mode="audio", tools=[], fc_duplex=True)
    assert "voice" not in omitted


def test_set_voice_validates_and_updates(journal, speaker):
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
        voice="hayley",
    )
    assert c.voice == "hayley"
    assert c.set_voice("little-my-90s") is True
    assert c.voice == "little-my-90s"  # no loop yet: applied directly
    assert c.set_voice("not-a-voice") is False
    assert c.voice == "little-my-90s"
    assert c.set_voice("") is False
