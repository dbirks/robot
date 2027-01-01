---
name: reachy-mini-wireless
description: Operate and provision a wireless Reachy Mini over SSH. Use for remote shell access, a fresh Debian/Raspberry Pi/VM setup, Tailscale and firewall hardening, systemd boot startup, MiniCPM configuration, camera and audio troubleshooting, and deployment or persistence issues. Discover addresses and credentials locally; never hardcode a device IP or secret.
---

# Wireless Reachy Mini over SSH

Use this runbook when working on a Reachy Mini that is controlled through SSH rather than directly attached USB. It covers the lessons from provisioning and operating a wireless unit; it is deliberately independent of a particular IP address, hostname, username, or SSH key.

Assume SSH keys are already configured on the controlling machine. Use the existing SSH alias or ask for one if it is missing. Do not scan networks or expose the daemon API to find a robot.

## Safety and source of truth

- Treat the robot checkout as **pull-only**. Keep code changes in this repository, commit and push them, then update the robot with a fast-forward pull.
- `.env`, `data/`, logs, faces, memories, recordings, credentials, and SSH private keys are device-local state, not source code. Never commit or publish them.
- Do not copy a private key onto the robot. The user enters API keys directly in the robot's `.env`; keep that file mode `600`.
- Use `systemctl` for service lifecycle operations. Never use broad `pkill`, `killall`, or pattern-based `kill` commands. If a process must be stopped individually, use only an exact PID started or verified in the current session.
- Do not change a separate orchestration cluster or another robot's configuration while working on one wireless unit unless explicitly asked.
- Preserve unsaved work: inspect `git status` before updating, and never use `git reset --hard` as a routine deployment step.

## SSH and network access

A typical controlling-machine setup is an SSH `Host` alias containing a discovered address, remote user, and identity file. Refer to it generically in commands:

```bash
ROBOT_SSH=reachy-mini  # example alias; replace with the actual alias
ssh "$ROBOT_SSH" 'hostname; id; uname -m; python3 --version; uptime'
```

Lessons:

- Do not rely on `reachy-mini.local` or mDNS resolving. Use the configured SSH alias or a tailnet address.
- Tailscale is useful for remote access, but authenticate and verify SSH over it **before** restricting the firewall.
- A restrictive firewall should generally allow only SSH and the Tailscale transport needed for remote administration. Do not expose the daemon API, media server, or unrelated services to the LAN.
- If disabling mDNS/Avahi advertising, verify that it does not remove access needed by the current connection path. Test the alternate path before cutting off the working one.
- For optional keys-only SSH hardening, validate the complete sshd configuration with `sshd -t` before restarting sshd, and keep a verified session open so a mistake cannot lock the operator out.

## Git and environment synchronization

The git repository is the code source of truth. The robot's `.env` and persistent `data/` files are separate configuration/state and do not travel with a git pull.

```bash
# On the controlling machine, after reviewing and committing changes:
git push origin main

# On the robot, only proceed if the checkout has no unreviewed local changes:
ssh "$ROBOT_SSH" 'cd ~/dev/robot && git status --short && git pull --ff-only'
```

A typical MiniCPM wireless `.env` contains device-appropriate values for:

```dotenv
REACHY_REALTIME_BACKEND=minicpm
REACHY_MEDIA_BACKEND=local
REACHY_HOST=localhost
MINICPM_VOICE=<configured-voice>
REACHY_MIC=<sounddevice-input-name>
REACHY_SPEAKER=<sounddevice-output-name>
REACHY_SPEAKER_GAIN=6.5
REACHY_SPEAKER_GAIN_MAX=8.0
```

The API-key environment variable named by `MINICPM_API_KEY_ENV` must be supplied by the operator; do not put its value in git or paste it into chat. After changing dependencies or environment files, run targeted tests and a shell smoke test rather than assuming a successful pull means the robot is healthy.

## Provision a fresh Linux/VM robot

1. Identify the OS, architecture, Python version, memory, and existing daemon service. Wireless units are often resource-constrained ARM machines; avoid unnecessary full-suite or model workloads.
2. Install `uv` using the official installer or the OS package. Install the distribution's libcamera/`rpicam` tools when the wireless camera is CSI-based; verify `command -v rpicam-vid`.
3. Clone the public repository over HTTPS, run `uv sync --extra kws`, and create `.env` with mode `600`.
4. Install the wake-word assets separately: `scripts/get_kws_model.sh`. `uv sync --extra kws` installs the Python dependency but does **not** fetch `models/kws/reachy-keywords.txt`.
5. Optionally install and authenticate Tailscale, then configure SSH/firewall policy as above.
6. Install and enable the user service below, then perform a real reboot test.

Do not enable unattended upgrades or reboot solely for package updates unless requested. A full OS upgrade can be large on a small robot and is not required for routine shell deployment.

## systemd: boot startup without sudo assumptions

On a wireless unit, the daemon is commonly a **system** service and the shell is a **user** service. The shell can run entirely as the robot user; do not assume passwordless sudo.

Use a user unit so audio ownership and `.env` access stay with that user:

```bash
ssh "$ROBOT_SSH" 'mkdir -p ~/.config/systemd/user ~/dev/robot/logs'
ssh "$ROBOT_SSH" 'cat > ~/.config/systemd/user/reachy-shell.service' <<'UNIT'
[Unit]
Description=Reachy Mini realtime shell
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/dev/robot
EnvironmentFile=%h/dev/robot/.env
ExecStart=%h/dev/robot/.venv/bin/python -m shell
Restart=on-failure
RestartSec=5
StandardOutput=append:%h/dev/robot/logs/reachy-shell.log
StandardError=append:%h/dev/robot/logs/reachy-shell.log

[Install]
WantedBy=default.target
UNIT

ssh "$ROBOT_SSH" 'systemctl --user daemon-reload && systemctl --user enable --now reachy-shell'
```

Important systemd lessons:

- User journals on some minimal images contain no user journal files. The `StandardOutput=`/`StandardError=` file redirects keep shell diagnostics readable even when `journalctl --user` is empty.
- Do not blindly copy `BindsTo=reachy-mini-daemon.service` into this wireless user unit: a user unit cannot depend on a system unit in that way. Current `RobotLink.connect()` retries the daemon for roughly 30 seconds, covering the cold-boot ordering race.
- On installations where daemon and shell are both user units, `BindsTo` can mean restarting the daemon also stops the shell and leaves it stopped. Restart the shell after the daemon in that setup.
- Enabling boot-time user services without login requires lingering:

  ```bash
  ssh "$ROBOT_SSH" 'sudo loginctl enable-linger "$(id -un)"'
  ```

  If sudo needs a password, ask the operator to run that command interactively. Verify with `loginctl show-user <user> -p Linger`; do not claim it worked without checking.

## Health checks: an active service is not enough

Inspect the actual robot state from inside the unit's environment:

```bash
ssh "$ROBOT_SSH" 'systemctl --user is-enabled reachy-shell; systemctl --user is-active reachy-shell'
ssh "$ROBOT_SSH" 'tail -n 60 ~/dev/robot/logs/reachy-shell.log'
ssh "$ROBOT_SSH" 'curl -fsS http://127.0.0.1:8000/api/daemon/status; echo; curl -fsS http://127.0.0.1:8000/api/motors/status'
```

- `state: running` does not prove the face is awake. Check `backend_status` and `motor_control_mode`; `disabled` means the head can remain folded.
- Wireless daemons may start with `--no-wake-up-on-start`. Current `RobotLink.connect()` best-effort enables motor control after connecting. If it is still disabled, investigate the connection and daemon rather than repeatedly restarting everything.
- Check `data/events.db` for `robot.connection`, `realtime.connected`, `speaker.volume`, and camera events when logs are insufficient. The `realtime.connected` payload reports the actual session mode and voice.
- After provisioning, reboot the machine and verify SSH, daemon, shell, motors, camera frames, audible output, voice, and volume again. A service restart alone does not test linger or boot ordering.

## Camera paths: USB V4L2 versus wireless CSI

| Robot camera | Configuration | Current frame source |
|---|---|---|
| USB Lite with a V4L2 camera node | `REACHY_MEDIA_BACKEND=no_media` | `CameraGrabber` finds the V4L2 node whose name contains `reachy` |
| Wireless CSI/libcamera sensor without a usable V4L2 node | `REACHY_MEDIA_BACKEND=local` | `RpicamGrabber`, reading an MJPEG stream from `rpicam-vid` |

Critical lessons:

- A wireless CSI camera may appear as `unicam`, ISP capture nodes, or nothing usable in V4L2. The absence of a Reachy-named `/dev/videoN` is expected; it is not proof that the camera is broken.
- Keep the shell's robot connection on `no_media`. Do **not** fix camera access by calling `/api/media/acquire` or switching the shell to the SDK `local` media backend: the daemon media server can also take the microphone and conflict with the shell's ALSA/PipeWire owners.
- The current wireless path is `rpicam-vid`, not the daemon IPC socket. Older comments in `shell/robot.py`, `shell/config.py`, and `docs/knobs.md` still mention SDK/IPC media behavior; prefer the active selection in `shell/__main__.py` and `RpicamGrabber` in `shell/camera.py` when they disagree.
- `mode=omni` in the MiniCPM session indicates that camera frames are being sent. Audio-only fallback means the camera still needs investigation.

## Audio, voice, and persistent settings

- Only `shell/audio/` should own the microphone and speaker. Do not start the legacy `app` loop or another TTS service alongside the shell; a second owner can steal audio or silence cancellation.
- For direct ALSA `hw:N,M` devices, `SpeakerOwner.open()` tries to set both `PCM` and `PCM,1` to 100%. These are separate hardware gain stages; maxing only one can leave the robot quiet. Inspect `amixer -c <card> scontrols` rather than assuming every card has both controls.
- The `set_volume` tool reports **0–100% of the software-gain ceiling**, not raw gain multiplied by 100. Hardware being at 100% does not imply there is no software gain available, and values such as 500% are a scale bug, not a valid setting.
- `REACHY_SPEAKER_GAIN` is the startup default; `REACHY_SPEAKER_GAIN_MAX` is the ceiling represented by 100%. Hardware gain, software gain, voice loudness, and clipping are separate concerns.
- MiniCPM voice and volume choices persist in `data/voice.json` and `data/volume.json`. These files **override** `MINICPM_VOICE` and `REACHY_SPEAKER_GAIN` at startup. When intentionally changing a default, inspect the persisted file first; move it aside rather than deleting it blindly.
- New bridge voices must be added to the voice list, tool schemas/descriptions, documentation, and tests. Setting `.env` alone does not make an unknown voice valid.

## Final verification checklist

Before considering a new or rebooted wireless unit done:

- [ ] Git fast-forwarded without destroying local changes; `.env` remains device-local and mode `600`.
- [ ] SSH works through the intended primary and fallback paths.
- [ ] `reachy-shell` is enabled and active, and lingering is verified if boot startup is required.
- [ ] Daemon and motor state are healthy, not merely `state: running`.
- [ ] MiniCPM session is connected in the expected mode and with the expected voice.
- [ ] Camera frames are flowing on the correct camera path.
- [ ] Audio is audible without clipping, and volume persists across restart.
- [ ] Voice choice persists across restart, or the intentional `.env` default has actually taken effect.
- [ ] Wake-word model exists if wake-word operation is expected.
- [ ] A real reboot, not just a service restart, preserves the working setup.
