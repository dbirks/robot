# Knobs — the authoritative table

Every `REACHY_*` / `S2S_*` / `DASHBOARD_*` / `LLAMA_*` name an operator is allowed to
type, **the reader that consumes it** (file:line, or symbol where the file moves), and
what each room resolves today. If a name is not in this table, setting it does nothing:
no code reads it, and nothing will ever warn you. That is how an hour dies at a booth.

Verify any row in one command — hardware-free, opens no audio, connects to no robot:

```bash
REACHY_ENV=hackday .venv/bin/python -m shell --print-env | grep -E '"(env|attention_profile|tools_include|tools_exclude|memory_namespace|memories_path|learn_facts|auto_sleep_s|greeter_enabled|greeter_face_centering|greeter_scan|motion_hz|xmos_agc_max_gain)"'
```

Precedence, lowest to highest: **code default → `envs/<env>.yaml` → process
environment (`.env` included)**. A name that appears in *both* the env file and the
process environment has a dead line in the file, with no error and no log
(docs/environments.md hard rule 5). `deploy/README.md` "Changing rooms" is the procedure;
this file is the index.

`read by` names the **first** reader — the one that decides whether the name exists at
all. `shell/config.py` was edited twice while this table was being written, so the shell's own
readers are named by **symbol** (the `ShellConfig` field or helper), not by line: a line cite
into a live file is wrong within a day. Same rule for the files that move most
(`shell/__main__.py`, `shell/sleep.py`, `shell/audio/speaker.py`, `shell/motion/**`,
`dashboard/journal_read.py`). Line numbers are kept only where they are quiet and
load-bearing: the launch scripts, the systemd units, `dashboard/server.py`.

## 1. Process environment — the shell (`python -m shell`)

All rows: `shell/config.py` reads the variable, `shell/env.py` `LAYERS` gives the env
file key that fills the same field when the process variable is unset or empty.

| Name | Read by | Effect | home | hackday |
|---|---|---|---|---|
| `REACHY_ENV` | `shell/config.py` `REACHY_ENV_VAR` + `shell/env.py` `resolve_env_name()` | picks `envs/<name>.yaml`; **never** settable from the file itself | unset → `home` | `hackday` (`.env`) |
| `REACHY_INSTRUCTIONS` | `shell/config.py` `instructions` | whole system prompt (`persona_instructions()` appends `TOOLS_NOTE`+`TIME_NOTE`) | `envs/home.yaml` `persona.instructions` (inline, and it still outranks `personas/obama.yaml` — the A2 byte-exact bar) | `personas/obama.yaml` `instructions`, via `persona.name: obama`; **no inline block** since 2026-10-13 (owner decision, David Birks: "make it really Obama... we're doing that on purpose"), so the persona file is the only source of the booth's words |
| `REACHY_PROFILE` | `shell/config.py` `attention_profile` | attention profile name, `shell/attention/profiles.py` | `quiet` | `event` |
| `REACHY_TOOLS_INCLUDE` | `shell/config.py` `tools_include` | comma list; empty = every tool the shell knows (22) | unset | unset |
| `REACHY_TOOLS_EXCLUDE` | `shell/config.py` `tools_exclude` | comma list; always wins over include | unset | `go_to_sleep, reset_conversation, identify_face, learn_face, forget_face` → 16 tools |
| `REACHY_MEMORY_NAMESPACE` | `shell/config.py` `_memory_namespace()` | which `data/memories.<ns>.json`; empty = follow the env name; a non-`home` room landing on `home` is a hard `EnvError` (`guard_memory_namespace`) | `home` | `hackday` |
| `REACHY_LEARN_FACTS` | `shell/config.py` `learn_facts` (`_bool_env`: `0/false/no/off`) | unprompted fact mining on compaction; also strips the standing prompt sentence (`reconcile_learn_facts_prompt`) | true | false |
| `REACHY_GREETER` | `shell/config.py` `greeter_enabled` | proactive hello (`shell/vision/greeter.py`) | false | true |
| `REACHY_GREETER_DEBUG` | `shell/config.py` `greeter_debug` | log every dwell/angle/verdict; no behaviour change | false | false |
| `REACHY_GREETER_MAX_PER_HOUR` | `shell/config.py` `greeter_max_per_hour` | hard room-rate ceiling | 6 | 6 |
| `REACHY_EMOTE_MAX_S` | `shell/motion/emotes.py` `emote_max_s` | how long one gesture may hold the animation queue (default **7.0**; `0` = the library's own length) | `sad1.json` runs 9.7 s and `curious1.json` 11.8 s raw. Over the ceiling the keyframes are **scaled, never dropped** - a truncated gesture stops mid-shape, a quicker one still reads as the same gesture. The owner plays queued animations in order, so an uncapped emote parks his head in a feeling past the end of a booth turn. Nonsense falls back to 7.0 |
| `REACHY_DANCE_MAX_S` | `shell/motion/dances.py` `dance_max_s` (reads the process variable directly, like `REACHY_EMOTE_MAX_S`; **no** `shell/env.py` `LAYERS` key, so `envs/*.yaml` cannot set it) | how long one dance routine may hold the animation queue (default **6.0**; `0` = the library's own length) | 6.0 (code default) | 6.0 (code default). Added with the `dance` tool and the vendor's dances library (`pollen-robotics/reachy-mini-dances-library`, 19 clips). Nothing in the pack needs it today - measured raw lengths are 1.82-5.00 s, all inside 6.0 - so this is a ceiling for a pack Pollen owns, not a trim for the one on disk: the day an 18 s clip lands upstream, the default becomes "perform it faster", not "his head is busy for the rest of the guest's turn". Same rule as the row above: durations scale, keyframes are never dropped. It is deliberately a **separate** number from `REACHY_EMOTE_MAX_S`; sharing one would mean either trimming a 5 s dance to fit a 12 s shrug or letting a 12 s emotion hold the queue because dances are short. Nonsense falls back to 6.0 |
| `REACHY_CAMERA_WARMUP_DEADLINE_S` | `shell/camera.py` `warmup_deadline_s` | wall-clock bound on the whole warm-up (default **6.0**) | Added with `05ee23c` and left out of this table until now - the lane that introduced it died on a backend 429 before documenting it, which is exactly how a knob becomes folklore. A dead/unpowered camera answers with a speakable reason after about one select timeout instead of paying 5 x 10 s; `shell.tools.CAMERA_TIMEOUT_S` is pinned against `warmup_worst_case_s()` by `tests/test_tool_timeouts.py` |
| `REACHY_GREETER_DWELL_S` | `shell/config.py` `greeter_dwell_s` | how long a face must look at him | 2.0 | 2.0 |
| `REACHY_GREETER_MIN_SPACING_S` | `shell/config.py` `greeter_min_spacing_s` (file key `behaviour.greeter_cooldown_s`) | global spacing | 120 | 120 |
| `REACHY_GREETER_GROUP_MIN_SPACING_S` | `shell/config.py` `greeter_group_min_spacing_s` (file key `behaviour.greeter_group_cooldown_s`) | group-notice spacing | 300 | 300 |
| `REACHY_GREETER_IDLE_FPS` | `shell/config.py` `greeter_idle_fps` | detector poll on an empty room | 2 | 2 |
| `REACHY_GREETER_ENGAGED_FPS` | `shell/config.py` `greeter_engaged_fps` | detector poll while a face is in frame | 3 | 3 |
| `REACHY_GREETER_FACE_CENTERING` | `shell/config.py` `greeter_face_centering`; consumed in `shell/__main__.py` (`face_centering=cfg.greeter_face_centering`) → `Greeter.face_centering`; policy `shell/vision/greeter.py` `_aim_target` + `_center` | **lock-on: aim the head at a face and keep it there.** Runs at poll rate on whatever this sample saw, from the first sighting, so it starts *before* the dwell gate closes — the dwell decides who gets spoken to, not who gets looked at. The command is `gaze_yaw_deg - FACE_FOLLOW_GAIN * Face.azimuth_deg`: the azimuth is head-relative (`shell/vision/gaze.py`, camera on the head) and positive to the right of the image, while `MotionOwner.look_at` is positive to the robot's LEFT (`shell/robot_tools.py` `look_left`/`look_right`, pinned at `tests/test_robot_tools.py:205-206`), so the raw number is both the wrong sign and positive feedback — that is the chase `_scan` exists to avoid. `FACE_FOLLOW_GAIN` (0.6) and `FACE_FOLLOW_DEADBAND_DEG` (2.5) are the legacy `OVERSHOOT_SCALE`/`FACE_DEAD_ZONE` (`app/face_tracker.py:13`, `app/movement_manager.py:20`), not new tuning; `hold_s=REAIM_HOLD_S` (3.0) is refreshed every poll. With nobody qualified it still aims at a face that clears the gate's own `min_det_score` and area band, which is what makes a peripheral person reachable at all (`centre_band` refuses anything over ~24° off dead ahead, and `face.present` can only ever be written for faces already inside it). Stands down for `busy`/`sleeping` and for any `gaze_source` outside `FOLLOW_SOURCES` (`home`/`scan`/`face`) — a `wake`/`doa` turn or a tool look owns the head, because `look_at` has no priority. Pitch is never aimed: `Face` has no vertical bearing. Yaw-only, no device call, nothing written. Measured: the first `greeter.fired` row in `data/events.db` landed 2026-10-13 18:44 (`dwell_s` 2.0, `azimuth_deg` -18.8, `area_share` 0.0213 — admitted by hysteresis, not the 0.025 floor) with this knob on and the lock-on itself still aiming at the raw azimuth | **false** (code default; the file does not set `behaviour.greeter_face_centering`) | **true** — `envs/hackday.yaml` `behaviour.greeter_face_centering: true`, lock-on live at the booth (David, 2026-10-13). `tests/test_env.py` pins the two rooms apart, so a flipped default here goes red rather than silent. `tests/test_vision_greeter_lockon.py` pins the sign, the compensation, the deadband and the yield rule offline, including tonight's build run against the same fake room |
| `REACHY_AUTO_SLEEP_S` | `shell/config.py` `auto_sleep_s`; consumer `shell/sleep.py` (`AutoSleep`) | lie down after N s of silence with nobody engaged; 0 = never | 0 | 0 |
| `REACHY_GREETER_SCAN` | `shell/config.py` `greeter_scan` (file key `behaviour.greeter_scan`) → `Greeter.scan`; policy `shell/vision/greeter.py` `_scan`, journal row `motion.scan` (`shell/journal.py` `MOTION_SCAN`) | **the idle search sweep.** Only ever runs from the nobody-looking branch of `sample()` with **zero live tracks** and `scan_settle_s` (3.0 s) quiet since the last sighting: head-relative azimuth (`shell/vision/gaze.py` `azimuth_deg`) means panning under a live track would rewrite the bearing `TRACK_MATCH_AZIMUTH` matches on and split one person into several dwell-less tracks. Ping-pong from dead ahead, 10° detents, clamped to **±35°** (`SCAN_LIMIT_DEG`), never more than one detent per second (`SCAN_STEP_S=1.2`), via `MotionOwner.look_at(source="scan", hold_s=2.5)` — the bottom of the gaze stack, so a `wake`/`doa` turn or a tool look writes over it and an emote (priority 0, no-preempt) blends over it; while `gaze_source` is anything but `home`/`scan` the sweep stands down instead of fighting for the head. Stops the instant a face appears — with `REACHY_GREETER_FACE_CENTERING` on, any face in frame owns the head through `_center` instead, so the sweep and the lock-on never both hold it. Off means **byte-identical to before this knob existed**: no aims, no rows, same verdict strings. `tests/test_vision_greeter_scan.py` pins all of it offline. | **false** (code default; the file does not set `behaviour.greeter_scan`) | **true** — `envs/hackday.yaml` `behaviour.greeter_scan: true`, pinned by `tests/test_env.py`, and LIVE at the booth since the 18:30 restart (33 `motion.scan` rows and counting in `data/events.db`; the ping-pong clamp at ±35° is why the journalled detents land on multiples of 5 rather than 10). **Never watched on the bench with a person in it** (the servos have had about a minute of powered time in their life): the sweep is for the empty room, and the row above is what takes the head over the moment it finds anybody. The tell that the name is live: the `greeter search sweep off` line (`shell/__main__.py`, greeter assembly) stops appearing, and `motion.scan` rows appear in `data/events.db`. |
| `REACHY_MIC` / `REACHY_SPEAKER` | `shell/config.py` `mic_device`, `speaker_device` | audio device select; the only legal owner is `shell/audio/` (ADR 0002) | system default | system default |
| `REACHY_XMOS_AGC_MAX_GAIN` | `shell/config.py` `xmos_agc_max_gain` (`shell/audio/xmos_tuning.py`) | AGC ceiling; 0 turns AGC off (ADR 0005) | 10 | 6 |
| `REACHY_XMOS_BEAM_FOCUS` | `shell/config.py` `xmos_beam_focus` | steer both fixed beams at the wake-word direction | true | true |
| `REACHY_MOTION_HZ` | `shell/config.py` `motion_hz` | motion control-loop rate; lower it if CPU is tight (ADR 0006) | 50 | 50 |
| `REACHY_COMPACT_AFTER_S` / `REACHY_RESET_AFTER_S` | `shell/config.py` `compact_after_s`, `reset_after_s` (used by `shell/conversation.py`) | summary compaction / fresh-session timers | 180 / 300 | 180 / 300 |
| `REACHY_MAX_TURN_S` | `shell/config.py` `max_turn_s` (also named in `scripts/run_s2s.sh:51`) | shell force-ends a longer turn by feeding silence | 15 | 15 |
| `REACHY_ACK_DIR` | `shell/config.py` `ack_dir` | `<dir>/wake/*.wav`, `<dir>/think/*.wav` | `sounds/acks/obama` | `sounds/acks/obama` |
| `REACHY_PERSONA` | `shell/env.py` `PERSONA_VAR` / `persona_selection()` | names `personas/<name>.yaml`; outranks `persona.name:` in the file. Stamped by `deploy/generated/persona.env`, **never** with `REACHY_INSTRUCTIONS` | `obama` | `obama` (was `marvin` until 2026-10-13; the room's file names it, and a stamped `persona.env` with `REACHY_PERSONA=marvin` still outranks the file and moves the booth back to the Marvin words in the same Obama voice) |
| `S2S_URL` | `shell/config.py` `s2s_url` | realtime websocket | `ws://127.0.0.1:8765/v1/realtime` | same |
| `LLM_BASE_URL` / `LLM_MODEL` | `shell/config.py` `llm_base_url`, `llm_model` | side-channel llama.cpp (compaction); `LLM_MODEL` is also the s2s `--model_name` (`scripts/run_s2s.sh:136`) | `.env` | `.env` |
| `DATA_DIR` | `shell/config.py` `data_dir` | moves `events.db` and `memories.*.json` | `data` | `data` |
| `KWS_MODEL_DIR` | `shell/config.py` `kws_model_dir`, `scripts/get_kws_model.sh:10` | wake-word model dir | `models/kws` | `models/kws` |
| `VISION_BASE_URL` / `VISION_MODEL` | `shell/robot_tools.py:72` | separate CPU VLM instead of the chat model's `--mmproj` | unset (commented in `.env`) | unset |

## 2. Process environment — the other processes

| Name | Read by | Effect | Notes |
|---|---|---|---|
| `DASHBOARD_HOST` | `dashboard/server.py:967` | bind address; empty = `127.0.0.1` | Port is **hardcoded 3001** (`dashboard/server.py:968`): there is no `DASHBOARD_PORT`, despite `scripts/booth_recovery.sh` carrying a local shell variable of that name. `/` and `/faces` serve *home* data, so `0.0.0.0` is a deliberate act (deploy/README.md). |
| `REACHY_DASHBOARD_READONLY` | `dashboard/env_panel.py:45,135` via `dashboard/server.py:55` | every mutating route refuses with a visible message | Off by default; the process has no auth at all. |
| `S2S_PORT` | `scripts/run_s2s.sh:121` | websocket port | Only `run_s2s.sh` reads it. `shell/config.py` does **not**: `S2S_URL` is one string, and moving the port without rewriting `S2S_URL` splits the two processes. |
| `S2S_TTS` | `scripts/run_s2s.sh:113` | `kokoro` \| `qwen3` \| anything else = upstream default | tonight `.env` sets `qwen3` |
| `S2S_STT` | `scripts/run_s2s.sh:122` | STT backend | default `parakeet-tdt` |
| `S2S_PARAKEET_MODEL` / `S2S_PARAKEET_DEVICE` | `scripts/run_s2s.sh:123`, `:124` | model id / device (CPU fp32 is the measured choice, ADR 0004) | |
| `S2S_QWEN3_MODEL` / `S2S_QWEN3_TALKER_GGUF` / `S2S_QWEN3_CODEC_GGUF` / `S2S_QWEN3_SPEAKER` / `S2S_QWEN3_QUANT` | `scripts/run_s2s.sh:73-81` | the Qwen3-TTS voice | Read **once at startup**: a voice change costs a `reachy-s2s` restart, measured 20-46 s of dead air. `persona.env` outranks `.env` for these keys (deploy/README.md). No pins line for tonight's 1.7B talker — `docs/pins.yaml` `tts_trial` is the 0.6B candidate. |
| `S2S_QWEN3_INSTRUCT` | `scripts/run_s2s.sh:97-99` → upstream `--qwen3_tts_instruct` | the voice **style** line: `personas/<name>.yaml voice.instruct`, stamped by `scripts/apply_env.py`. Passed **only when non-empty**; empty/absent sends no flag at all, which is upstream's `None` | Every shipped persona carries `instruct: ""` tonight, so the flag is **off** in both rooms: the voice is the Obama talker GGUF plus its speaker embedding, unstyled. It is live plumbing, not decoration, and it is what a second (VoiceDesign) voice will use. |
| `QWENTTS_CPP_LIBRARY` | `scripts/run_s2s.sh:71`, read by `scripts/measure_tts.py` | which `libqwen.so` the qwen3 backend loads | **must** be the pinned `~/dev/qwentts.cpp/build-cuda61/libqwen.so`: the PyPI wheel has no sm_61 kernels (ADR 0004). A `buildcpu` variant would be the only way to get a real `--device cpu`, and note that a CUDA-built lib picks CUDA0 whatever `--device` says |
| `S2S_KOKORO_DEVICE` | `scripts/run_s2s.sh:66` | `cuda` \| `cpu` for the Kokoro path | tonight the engine is qwen3, so this is inert unless `S2S_TTS=kokoro` |
| `KOKORO_VOICE` | `scripts/run_s2s.sh:64` | kokoro voice id | also read by the **legacy** `app/tts_service.py:17` |
| `S2S_LIVE_TRANSCRIPTION`, `S2S_MAX_SPEECH_MS`, `S2S_VAD_THRESH`, `S2S_REOPEN_MS` | `scripts/run_s2s.sh:126-130` | upstream endpointing knobs | CPU cost of live transcription is unmeasured (ADR 0006) |
| `S2S_DIR`, `S2S_REF` | `scripts/run_s2s.sh:18`, `scripts/install_s2s.sh:7,9` | where the pinned service lives (`~/.local/share/reachy/speech-to-speech`) | |
| `HF_HUB_OFFLINE` | `scripts/run_s2s.sh:29`, pinned `Environment=` in `deploy/systemd/reachy-s2s.service` | offline mode | First run on a fresh box needs `HF_HUB_OFFLINE=0` once. |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | `scripts/run_s2s.sh:24,27` | where the service reaches the LLM | **Default is the proxy on :8081.** Put `OPENAI_BASE_URL=http://localhost:8080/v1` in `.env` — as `.env.example:29` shows — and the name-fixing proxy (`reachy-llm-proxy`) is silently bypassed and "Reachy" goes back to being mis-heard. Use `S2S_URL`/`.env` only when you mean to. |
| `LLAMA_MODEL_PATH`, `LLAMA_MMPROJ_PATH` | `scripts/run_llama_server.sh:16`, `:22` | the GGUF + projector | live defaults are `models/gguf/mtp/Qwen3.5-4B-UD-Q4_K_XL.gguf` and `models/gguf/mtp/mmproj-F16.gguf` — **not** the `qwen3.5-4b-q4_k_m.gguf` / `mmproj-BF16.gguf` pair `README.md` still tells you to download (Pascal has no BF16, ADR 0004) |
| `LLAMA_CTX` | `scripts/run_llama_server.sh:36` | total context across `LLAMA_PARALLEL` slots | default **24576** (2 × 12K), not the 4096 `README.md` quotes |
| `LLAMA_PORT`, `LLAMA_HOST`, `LLAMA_PARALLEL`, `LLAMA_GPU_LAYERS`, `LLAMA_THREADS`, `LLAMA_FLASH_ATTN`, `LLAMA_CACHE_TYPE_K/_V`, `LLAMA_CACHE_REUSE`, `LLAMA_SERVER_BIN`, `LLAMA_DIR` | `scripts/run_llama_server.sh:24-96` | the llama.cpp serving flags | KV types must stay matched (ADR 0004) |
| `LLM_API_KEY` | `app/config.py:15` (legacy loop); the service uses `OPENAI_API_KEY` (`scripts/run_s2s.sh:24`) | the local path still needs a dummy string | `shell/config.py` has no `LLM_API_KEY` reader |
| `TTS_ENGINE` / `TTS_SERVER_URL` / `TTS_SPEAKER` / `KOKORO_LANG` / `KOKORO_DEVICE` | `app/tts_service.py:14-22` | **legacy loop only** (`python -m app`); the realtime stack's engine is `S2S_TTS` | live `.env` sets `TTS_ENGINE=kokoro`, which changes nothing for `reachy-shell` |
| `REACHY_DAEMON_URL` | `scripts/bench_emotes.py [--repeats N] [--group a,b] [--limit N] [--list] [--json] [--verbose]` | yes (`scripts/bench_emotes.py`) — asks the LIVE model whether it routes speech to `play_emotion`, `--repeats` times per case; reports **accuracy** and **agreement** separately because 0.59/1.00 was tonight's first result. Needs llama.cpp up; `--list` makes zero calls, which `tests/test_bench_emotes.py` enforces |
| `scripts/measure_tts.py --device cuda\|cpu --config <json> [--lines N] [--list-speakers] [--force]` | yes (`scripts/measure_tts.py`) — the ADR 0006 gate: renders fixed lines to WAV files (never the speaker), reports RTF / peak VRAM / file sizes, refuses 76-byte LFS stubs, and refuses to load unless nvidia-smi shows room. TTFA is reported as n/a, not inferred |
| `scripts/booth_recovery.sh:40` | where the recovery script asks `/api/media/status` | `shell/camera.py:86` hardcodes `http://localhost:8000`; the shell does **not** read this variable |
| `REACHY_INSTRUCTIONS` (drop-in caution) | see §1 | `deploy/generated/persona.env` deliberately never sets it | one global file read by both rooms |
| `REACHY_DASHBOARD_URL` | `deploy/kiosk/kiosk.xinitrc:14` | the page the kiosk opens | default `http://127.0.0.1:3001/conversation`. The session waits up to 30 s for it to answer before navigating, because `chromium --kiosk` has no retry and a lost boot race leaves "This site can't be reached" on a booth screen with no keyboard to fix it |
| `REACHY_KIOSK_SCALE` | `deploy/kiosk/kiosk.xinitrc:22` → chromium `--force-device-scale-factor` | device pixel ratio of the attendee panel | **default 2**, new 2026-10-13. The booth panel is a Samsung LS27A800U, 27" at 3840x2160, and X negotiates it correctly - so an unscaled CSS-pixel dashboard paints 1:1 at 163 PPI and reads as a postage stamp (measured on the live screen: 8.3M px, 1.59% dark text). 2 makes the canvas a logical 1920x1080 and rasterises text at 2x. Raise to 2.5 if the room keeps people more than a metre back |
| `REACHY_KIOSK_PROFILE` | `deploy/kiosk/kiosk.xinitrc:15` → chromium `--user-data-dir` | throwaway profile dir | deliberately not `--incognito`: keeps a crash bubble or a "restore pages" dialog from gating the demo while leaving page state alone |
| `REACHY_REALTIME_BACKEND` | `shell/config.py` `realtime_backend` | `s2s` (default, pinned HF speech-to-speech) \| `minicpm` (native MiniCPM-o 5.5 full-duplex WebSocket, issue #53) | `s2s` | `s2s` |
| `MINICPM_URL` | `shell/config.py` `minicpm_url` | MiniCPM-o WebSocket endpoint (base URL; client sets `mode=audio\|omni` and `model=`) | `wss://llm-collective.e-gineering.com/v1/realtime` | — |
| `MINICPM_MODEL` | `shell/config.py` `minicpm_model` | model ID sent in query string | `minicpm-o-5-5` | — |
| `MINICPM_VOICE` | `shell/config.py` `minicpm_voice` → `MiniCpmRealtimeClient(voice=)` → `session.init` payload `voice` | per-session speaking voice for the MiniCPM bridge (`default` \| `hayley` \| `little-my-90s` \| `hayley-parent-trap`); the `set_voice` tool changes it live (takes effect on next session reconnect) | `hayley` (set in `.env`) | — |
| `REACHY_MEDIA_BACKEND` | `shell/config.py` `media_backend` → `RobotLink` (`ReachyMini(media_backend=)`) | SDK media backend: `no_media` (USB Lite, direct V4L2) \| `local` (wireless, daemon IPC socket; `no_media` releases the media server and the camera never appears) | `no_media` | — |
| `MINICPM_API_KEY_ENV` | `shell/config.py` `minicpm_api_key_env` | **name** of env var holding Bearer token (secret stays in env; empty = no auth header, e.g. local port-forward) | `LLMC_API_KEY` | — |
| `MINICPM_FC` | `shell/config.py` `minicpm_fc` (`_bool_env`) | native function calling (`fc_duplex: true`); `0` selects plain full-duplex A/B mode | `1` (true) | — |
| `MINICPM_CAMERA` | `shell/config.py` `minicpm_camera` (`_bool_env`) | stream camera frames in `omni` mode (falls back to `audio` if camera unavailable; never writes media to disk) | `1` (true) | — |
| `MINICPM_JPEG_QUALITY` | `shell/config.py` `minicpm_jpeg_quality` | JPEG quality (1-100) for `omni` video frames (scaled to fit 640×480) | `75` | — |
| `MINICPM_VIDEO_FPS` | `shell/config.py` `minicpm_video_fps` | `CameraStream` poll FPS in `minicpm` mode (matches 1 unit/s server cadence) | `1.0` | — |
| `MINICPM_FACE_GREET` | `shell/config.py` `minicpm_face_greet` (`_bool_env`) | background local face recognition (`shell/vision/face_greeter.py`) sending `input.standalone_event` greetings; inert until `data/known_faces.json` has >= 1 face | `1` (true) | — |
| `MINICPM_FACE_GREET_INTERVAL_S` | `shell/config.py` `minicpm_face_greet_interval_s` | seconds between face-greeter checks on `camera_stream.latest()` | `2.0` | — |
| `MINICPM_FACE_GREET_COOLDOWN_S` | `shell/config.py` `minicpm_face_greet_cooldown_s` | per-person cooldown between proactive greetings | `120.0` | — |
| `REACHY_SPEAKER_GAIN` | `shell/config.py` `speaker_gain` | software gain multiplier applied in `SpeakerOwner` for direct ALSA `minicpm` mode (where `wpctl @DEFAULT_SINK@` misses Reachy); `set_volume` adjusts it live | `6.5` | — |
| `REACHY_SPEAKER_GAIN_MAX` | `shell/config.py` `speaker_gain_max` | ceiling for `set_volume` (100% of its scale); hardware PCM is pinned at 100% by `SpeakerOwner.open` | `8.0` | — |
| `REACHY_LOCATION` | `shell/robot_tools.py` `make_web_handlers` | optional default city/state for `get_weather` (empty = `wttr.in` IP auto-detect) | unset | — |
| `SEARXNG_URL` | `shell/robot_tools.py` `make_web_handlers` | optional self-hosted SearXNG base URL (`format=json`) tried first for `web_search`; falls back to `ddgs` (`brave`/`bing`/`auto`) | unset | — |

## 3. Units an operator will be told to touch

`systemctl --user list-unit-files` on this box, 2026-10-12. The repo ships five stack units
(`deploy/systemd/`) plus two kiosk units (`deploy/kiosk/`); **four more that this box runs
live only in `~/.config/systemd/user/`** and are not versioned here — so a fresh machine
cannot `systemctl --user start` them from a checkout. That is the gap between
`deploy/README.md`'s install block and the box at the venue.

| Unit | Unit file | On this box | Notes |
|---|---|---|---|
| `reachy-mini-daemon` | `~/.config/systemd/user/` (outside the repo, Phase 2) | enabled, running | `ExecStart=uv run reachy-mini-daemon -p /dev/ttyACM0`; SDK 1.8.0; `--sim` is real (`reachy_mini/daemon/app/main.py:476`) |
| `llama-server` | `deploy/systemd/llama-server.service` | enabled, running | |
| `reachy-llm-proxy` | `deploy/systemd/reachy-llm-proxy.service` | enabled, running | :8081, must stay in front of llama.cpp |
| `reachy-s2s` | `deploy/systemd/reachy-s2s.service` | enabled, running | voice flags read once |
| `reachy-shell` | `deploy/systemd/reachy-shell.service` | enabled, running | the one audio owner (ADR 0002) |
| `reachy-vision` | `deploy/systemd/reachy-vision.service` | **disabled** here | optional CPU VLM, only with a text-only chat LLM |
| `reachy-dashboard` | `~/.config/systemd/user/` (outside the repo) | enabled, running | not in `deploy/systemd/`, though the docs tell you to restart it |
| `reachy-agent` | `~/.config/systemd/user/` | **disabled — retired** | see the warning below |
| `qwen3-tts` | `~/.config/systemd/user/` | **disabled — retired** | second model onto a card at 7.84/8 GB |
| `reachy-audio-init` | `/etc/systemd/system/` — a **system** unit | enabled, currently `failed` | see below |
| `reachy-kiosk`, `reachy-kiosk-watch` | `deploy/kiosk/` | **not installed** | staged, never verified on a screen (#37); `scripts/install_kiosk.sh --run` |

### Two facts that cost an hour when they are missing

- **`reachy-shell.service` declares `BindsTo=reachy-mini-daemon.service`
  (`deploy/systemd/reachy-shell.service:5`).** Restarting the daemon takes the shell
  down with it and does not bring it back: `systemctl --user show
  reachy-mini-daemon -p BoundBy` answers `BoundBy=reachy-shell.service`. Every documented
  `restart reachy-mini-daemon` must be followed by `start reachy-shell` — which is why
  `deploy/README.md` "Powering the robot back on" is a three-step block and not two.
- **`systemctl --user start reachy-agent` steals the audio.** It runs the legacy
  `python -m app`, a second mic and speaker owner (ADR 0002). While it is up, the live
  shell hears the room through the wrong device and its own voice stops being
  cancelled — with the shell still `active` in every status line. Both `reachy-agent`
  and `qwen3-tts` are retired (issue #22) and stay disabled; `scripts/booth_recovery.sh`
  never starts them and the dashboard cannot either (`check_env_safety.sh` check 11).

### One more, because `--user` cannot see it

`reachy-audio-init.service` is a **system** unit (`/etc/systemd/system/`), so
`systemctl --user --failed` never lists it. It is `enabled` and it is failing on this box
right now:

```
Process: 481 ExecStart=/usr/bin/amixer -c 3 set PCM,0 60 (code=exited, status=1/FAILURE)
```

Hardcoded card 3 no longer exists (`Invalid card number '3'`); match the card by name.
Until then: `systemctl status reachy-audio-init` (no `--user`), and do not read a
`--user --failed` "all clear" as "everything on this machine is healthy".
Tracked in `docs/environments.md` (V1).

## 4. Paths the docs name

| Path | Status |
|---|---|
| `data/events.db` | exists — the journal (`mode=ro` reads only; `mono` is per-process, never subtract across a restart) |
| `data/memories.home.json`, `data/memories.json` (legacy) | exist |
| `data/memories.hackday.json` | **absent by design** — the booth store starts empty (created on first explicit `remember`); `rm -f` is the documented purge |
| `data/known_faces.json` | exists, and is **one shared home file** — faces are not namespaced until B1, which is why the three face tools are excluded from `hackday` |
| `data/sessions.db` | exists (legacy dashboard store, last row 2026-07-28); never rendered by the new dashboard |
| `data/<...>/faces.<ns>.json` | **never implemented** — `docs/environments.md` schema v1 sketches it; B1 owns it |
| `sounds/acks/obama/{wake,think}` | exists — the only ack pool on this box |
| `models/kws/` | exists (`scripts/get_kws_model.sh`) |
| `models/gguf/mtp/Qwen3.5-4B-UD-Q4_K_XL.gguf`, `models/gguf/mtp/mmproj-F16.gguf` | exist — what the live unit loads |
| `models/gguf/qwen3.5-4b-q4_k_m.gguf`, `models/gguf/mmproj-BF16.gguf` | exist on disk but are the superseded pair that `README.md` still tells you to download |
| `models/qwen3-tts/*.gguf` | exist (the Qwen3-TTS weights) |
| `deploy/generated/persona.env` | **not present on this box** — `scripts/apply_env.py` renders it (gitignored); both units load it with `-` so its absence is legal, and means the persona picker has not been applied since a clean |
| `docs/pins.yaml` keys `services.speech-to-speech`, `services.llama-cpp`, `models.llm`, `models.llm_alternative`, `models.vlm`, `models.stt`, `models.tts_production`, `models.tts_trial`, `models.face_detection`, `models.face_detection_alt`, `models.kws`, `runtime.*` | all exist |
| `models.piper/` | exists — legacy Piper voice, live only when `TTS_ENGINE` is neither `kokoro` nor `qwen3` |

## 5. Script flags this repo advertises

All verified against the scripts' own argument parsing (no script was executed for a side
effect; `bash -n` on the shell ones):

| Command | Real? |
|---|---|
| `scripts/preflight_demo.sh`, `DEMO_ENV=hackday scripts/preflight_demo.sh` | yes (`scripts/preflight_demo.sh:21,101`) — it runs `check_env_safety.sh` and the suite as two of its steps |
| `bash scripts/check_env_safety.sh` | yes — **13** numbered checks; run it and read its own output, it prints one `ok`/`FAIL` line per check |
| `scripts/booth_recovery.sh [--dry-run\|-n] [--only <unit>] [--all] [--yes\|-y] [--no-preflight]` | yes (`scripts/booth_recovery.sh:55-67`) |
| `scripts/tail_journal.py --minutes N [--grep X] [--all] [--json] [--db PATH]` | yes (`scripts/tail_journal.py:169-173`) |
| `scripts/apply_env.py [--env] [--persona] [--out] [--lock] [--check] [--restart] [--strict] [--lock-held]` | yes (`scripts/apply_env.py:59-70`) |
| `.venv/bin/python scripts/bench_aec.py --person --out data/bench-aec.json` | yes — both flags are in `main()`'s parser (`scripts/bench_aec.py:885+`; that file is under active edit, so trust `--help` over a line number here) — opens the mic, so the shell must be stopped |
| `scripts/install_kiosk.sh [--run]` | yes (`scripts/install_kiosk.sh:23`) |
| `python -m shell --print-env \| --print-personas \| --migrate-memory` | yes (`shell/__main__.py` `_parser()`) |

## 6. Names a doc promised and the code never implemented

Called out rather than quietly deleted — each one was copied by somebody at some point:

| Name | Where it was promised | Verdict |
|---|---|---|
| `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE` | `README.md` "GPU Compatibility" / "VRAM Budget", `docs/setup-gtx1070-arch.md:34,97,102-103` | **never implemented** — nothing in `app/`, `shell/` or `scripts/` reads them (the legacy STT is Parakeet via `onnx_asr`, CPU-forced in `app/stt_service.py:12-21`, and the realtime STT device is `S2S_PARAKEET_DEVICE`). The "reliable fallback" these two lines promise does not exist. |
| `DASHBOARD_PORT` | implied by "port 3001" everywhere, and by a local variable in `scripts/booth_recovery.sh:45` | **never implemented** — `dashboard/server.py:968` hardcodes 3001. Changing the port means editing that line, not setting a variable. |
| `REACHY_DAEMON_URL` as a shell knob | `scripts/booth_recovery.sh:40` | real, but only for that script; `shell/camera.py:86` hardcodes `http://localhost:8000` |
| `greeter_quiet_minutes` | `docs/environments.md` schema-v1 sketch | **not read by the loader** (unknown keys are ignored on purpose); the shipped global limiter is `behaviour.greeter_cooldown_s` |
| `memory.namespace` → `faces.<ns>.json` | `docs/environments.md:46` | memories only; per-env faces is B1 and is why `hackday` drops the face tools |
| `REACHY_HEADER_FACE_CENTERING` | quoted in review as a doc'd knob | **never existed**; the real name is `REACHY_GREETER_FACE_CENTERING` (`shell/config.py` `greeter_face_centering`). Verified absent from the whole tree and from `git grep HEAD`. Nothing warns you when a name does not exist, so a drop-in carrying this misspelling is inert forever; the tell is positive. With the real name set, the `greeter head-centring off` line (`shell/__main__.py`, greeter assembly) stops appearing in the shell log — which is exactly what an operator on 2026-10-13 saw after setting `REACHY_GREETER_FACE_CENTERING=1` in `reachy-shell.service.d/20-greet-lock.conf`. |
| `vision` device env-file keys, `audio.device` | nowhere | do not invent them: use `REACHY_MIC` / `REACHY_SPEAKER` |

Anything added to `shell/env.py` `LAYERS` or `shell/config.py` must gain a row here in the
same PR — this table, `shell/env.py` `LAYERS` and `scripts/check_env_safety.sh` are the
three places one knob lives.
