"""Hardware-free unit tests for MiniCPM-o 5.5 native full-duplex client."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import numpy as np

from shell.conversation import ConversationMemory
from shell.realtime.minicpm_client import (
    MAX_TOOL_RESULT_CHARS,
    MiniCpmRealtimeClient,
    MiniCpmSlotBusy,
    build_minicpm_url,
    build_session_init_payload,
    encode_jpeg_frame,
    f32le_b64_to_pcm16,
    format_tool_result_content,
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


def test_empty_response_done_tick_is_ignored(journal, speaker):
    done_statuses: list[str] = []
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
        on_response_done=done_statuses.append,
    )

    async def run():
        await c.handle_event({"type": "response.done", "text": ""})
        await c.handle_event({"type": "response.done"})

    asyncio.run(run())
    assert done_statuses == []
    assert journal.find("response.completed") == []


def test_large_tool_result_is_truncated_under_3000_chars(journal, speaker):
    huge = {"ok": True, "backend": "brave", "results": [{"snippet": "x" * 1200} for _ in range(5)]}
    content, orig_len = format_tool_result_content(huge)
    assert orig_len > 5000
    assert len(content) <= MAX_TOOL_RESULT_CHARS < 3000
    parsed = json.loads(content)
    assert parsed["truncated"] is True
    assert parsed["ok"] is True

    router = FakeRouter(result=huge)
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
    c._session_id = "sess_trunc"

    async def run():
        await c.handle_event(
            {
                "type": "response.tool_call.done",
                "tool_call_id": "tc_big",
                "call": {"name": "web_search", "arguments": {"query": "shield surf"}},
            },
            ws=ws,
        )
        await asyncio.gather(*list(c._tool_tasks))

    asyncio.run(run())
    assert len(ws.sent) == 1
    assert len(ws.sent[0]["content"]) <= MAX_TOOL_RESULT_CHARS
    assert len(journal.find("tool.result_truncated")) == 1


def test_tool_loop_and_burst_circuit_breakers_trip_and_preserve_continuity(journal, speaker):
    clock = [100.0]
    notes: list[str] = []
    router = FakeRouter(result={"ok": True, "volume_percent": 100, "at_max": True})
    ws = FakeWS()
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=router,
        speaker=speaker,
        journal=journal,
        continuity_instructions=lambda reason: notes.append(reason) or f"\n\nContinuity ({reason})",
        now=lambda: clock[0],
    )

    async def run():
        c._loop = asyncio.get_running_loop()
        c._reset = asyncio.Event()
        c._ws = ws
        c._session_id = "sess_vol"
        # Spaced peekaboo calls (15s apart) must NOT trip.
        for i in range(5):
            await c.handle_event(
                {
                    "type": "response.tool_call.done",
                    "tool_call_id": f"peek_{i}",
                    "call": {"name": "peekaboo", "arguments": {}},
                },
                ws=ws,
            )
            clock[0] += 15.0
        assert not c._reset.is_set()

        # Rapid identical set_volume loop trips on 4th call within 8s.
        for i in range(5):
            await c.handle_event(
                {
                    "type": "response.tool_call.done",
                    "tool_call_id": f"vol_{i}",
                    "call": {"name": "set_volume", "arguments": {"level": "louder"}},
                },
                ws=ws,
            )
            clock[0] += 0.5
        if c._tool_tasks:
            await asyncio.gather(*list(c._tool_tasks))

    asyncio.run(run())
    assert notes == ["circuit_breaker:tool_loop"]
    assert "Continuity (circuit_breaker:tool_loop)" in c._extra_instructions
    # Only 3 of the 5 rapid set_volume calls executed before the 4th tripped the breaker.
    vol_calls = [name for name, _ in router.calls if name == "set_volume"]
    assert len(vol_calls) == 3
    breakers = journal.find("realtime.circuit_breaker")
    assert len(breakers) == 1
    assert breakers[0]["kind"] == "tool_loop"

    # Multi-tool cycle (look_left / look_right / look_center / look_around x 2) trips tool_burst.
    router2 = FakeRouter(result={"ok": True})
    c2 = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="test",
        tools=[],
        tool_router=router2,
        speaker=speaker,
        journal=journal,
        now=lambda: clock[0],
    )

    async def run_burst():
        c2._loop = asyncio.get_running_loop()
        c2._reset = asyncio.Event()
        c2._ws = ws
        c2._session_id = "sess_look"
        n = 0
        for _ in range(3):
            for tool in ("look_left", "look_right", "look_center", "look_around"):
                n += 1
                await c2.handle_event(
                    {
                        "type": "response.tool_call.done",
                        "tool_call_id": f"look_{n}",
                        "call": {"name": tool, "arguments": {}},
                    },
                    ws=ws,
                )
                clock[0] += 0.25
        if c2._tool_tasks:
            await asyncio.gather(*list(c2._tool_tasks))

    asyncio.run(run_burst())
    assert c2._reset is not None and c2._reset.is_set()
    assert len(router2.calls) == 7  # 8th call within 10s tripped tool_burst


def test_chunked_speech_loop_circuit_breaker_prunes_and_rotates(journal, speaker):
    clock = [500.0]

    async def summarize(prior, turns):
        return "They were discussing a woodworking video on YouTube."

    mem = ConversationMemory(journal, summarize, clock=lambda: clock[0])
    c = MiniCpmRealtimeClient(
        "ws://fake/v1/realtime",
        instructions="base",
        tools=[],
        tool_router=FakeRouter(),
        speaker=speaker,
        journal=journal,
        on_assistant_text=lambda text: mem.add("assistant", text),
        on_repeated_speech=mem.prune_repeated_tail,
        continuity_instructions=lambda reason: mem.continuity_note(reason=reason),
        now=lambda: clock[0],
    )

    async def run():
        c._loop = asyncio.get_running_loop()
        c._reset = asyncio.Event()
        c._session_id = "sess_tv"

        # Normal preface turn
        for chunk in ("Yes, it's a video", "of a wooden structure."):
            await c.handle_event({"type": "response.done", "text": chunk})
            clock[0] += 1.0
        assert not c._reset.is_set()

        # Face-greeter style repeats > 60s apart must NOT trip.
        for _ in range(3):
            await c.handle_event({"type": "response.done", "text": "Hi Timmy, let's play peekaboo!"})
            clock[0] += 90.0
        assert not c._reset.is_set()

        # Stuck 3-chunk sentence repeating 3x within 30s MUST trip on 3rd completion.
        for _ in range(3):
            for chunk in ("You can watch the video", "on the TV to see", "how they build it."):
                await c.handle_event({"type": "response.done", "text": chunk})
                clock[0] += 1.0
            clock[0] += 5.0

        assert c._reset.is_set()
        if mem._task is not None:
            await mem._task

    asyncio.run(run())
    breakers = journal.find("realtime.circuit_breaker")
    assert len(breakers) == 1
    assert breakers[0]["kind"] == "speech_loop"
    assert "wooden structure" in c._extra_instructions
    # Repeated tail was collapsed to a single copy in memory.turns.
    tv_mentions = [t for _, _, t in mem.turns if "watch the video" in t]
    assert len(tv_mentions) == 1


def test_sleep_closes_session_compacts_and_wakes_with_continuity(journal, speaker):
    sleeping = [False]
    ws1 = FakeWS([{"type": "session.created", "session_id": "s_awake_1"}])
    ws2 = FakeWS([{"type": "session.created", "session_id": "s_awake_2"}])
    sockets = [ws1, ws2]

    class _CM:
        def __init__(self, ws):
            self.ws = ws

        async def __aenter__(self):
            return self.ws

        async def __aexit__(self, *_):
            return False

    async def summarize(prior, turns):
        return "They checked that Costco is closed on New Year's Day."

    mem = ConversationMemory(journal, summarize)

    async def run():
        c = MiniCpmRealtimeClient(
            "ws://fake/v1/realtime",
            instructions=lambda: "Base persona.",
            tools=[],
            tool_router=FakeRouter(),
            speaker=speaker,
            journal=journal,
            use_camera=False,
            asleep=lambda: sleeping[0],
            on_sleep_disconnect=lambda: mem.start_compaction(),
            continuity_instructions=lambda reason: mem.continuity_note(reason=reason),
            on_assistant_text=lambda text: mem.add("assistant", text),
            connect=lambda _url: _CM(sockets.pop(0)),
            reconnect_s=0.05,
        )
        task = asyncio.create_task(c.run())
        await asyncio.sleep(0.05)
        assert c.connected is True

        await c.handle_event({"type": "response.done", "text": "Costco is closed today."})
        # Put robot to sleep -> session closes and compacts while asleep.
        sleeping[0] = True
        for _ in range(30):
            if not c.connected:
                break
            await asyncio.sleep(0.05)
        assert c.connected is False
        assert any(m.get("type") == "session.close" for m in ws1.sent)
        if mem._task is not None:
            await mem._task

        # Wake up -> opens fresh session seeded with compacted summary.
        sleeping[0] = False
        for _ in range(30):
            if c.connected and c._session_id == "s_awake_2":
                break
            await asyncio.sleep(0.05)
        assert c.connected is True
        assert c._session_id == "s_awake_2"
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    init2 = ws2.sent[0]["payload"]["system"]["segments"][0]["text"]
    assert "Base persona." in init2
    assert "Costco is closed on New Year's Day." in init2
    assert len(journal.find("realtime.sleep_pause")) == 1
