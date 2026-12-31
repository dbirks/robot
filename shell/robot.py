"""The shell's one connection to the Reachy Mini daemon.

Duck-type compatible with app.robot_state.RobotConnection (`.mini`,
`.connected`, `.config.reachy_host`) so the legacy tool handlers run
unchanged against it during the migration window.

Connects with media_backend="no_media": this process owns audio (ADR 0002)
and the SDK contract for no_media is "the daemon releases camera and mic for
direct access". Robot absent is a normal state, never an exception: tools
then answer {"ok": False, "error": "Robot not connected"} (CLAUDE.md).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from . import journal as J

log = logging.getLogger("shell.robot")


@dataclass
class _RobotConfig:
    reachy_host: str = field(default_factory=lambda: os.getenv("REACHY_HOST", "localhost"))


class RobotLink:
    def __init__(self, journal=None, *, timeout_s: float = 5.0) -> None:
        self.config = _RobotConfig()
        self.journal = journal
        self.timeout_s = timeout_s
        self.mini = None

    @property
    def connected(self) -> bool:
        return self.mini is not None

    @property
    def daemon_url(self) -> str:
        return f"http://{self.config.reachy_host}:8000"

    @property
    def media(self):
        """SDK MediaManager when connected (used by SdkMediaGrabber on the
        wireless unit, whose camera only exists behind the daemon)."""
        return getattr(self.mini, "media", None) if self.mini is not None else None

    def connect(self, attempts: int = 10, retry_delay_s: float = 3.0) -> bool:
        """Best effort; returns whether a robot is attached. Never raises.

        Retries: on a cold boot the shell (user unit) can start seconds
        before the daemon (system service) accepts connections, and a
        single failed attempt used to leave the robot unconnected (and
        its motors disabled) for the whole session."""
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                from reachy_mini import ReachyMini

                # Always no_media: this process owns audio (ADR 0002) and the
                # daemon releases camera/mic for direct access. On the wireless
                # unit the CSI camera only exists behind the daemon's IPC
                # socket, so shell/camera.py reads it with a GStreamer
                # unixfdsrc pipeline (GstIpcGrabber) after POSTing
                # /api/media/acquire - the SDK's LOCAL backend also grabs
                # audio via GStreamer and fights the ALSA owners.
                self.mini = ReachyMini(
                    host=self.config.reachy_host,
                    media_backend="no_media",
                    timeout=self.timeout_s,
                )
                log.info("connected to Reachy Mini daemon at %s", self.config.reachy_host)
                # The wireless daemon boots with --no-wake-up-on-start, so its
                # motor control sits Disabled until something enables it (the
                # face stays folded and `ready` stays false). Enable it here,
                # best effort: a daemon that already wakes itself (USB Lite)
                # just re-asserts Enabled. Never raises.
                try:
                    import requests

                    r = requests.post(f"{self.daemon_url}/api/motors/set_mode/enabled", timeout=5.0)
                    log.info("motor mode enabled: %s", r.text[:80])
                except Exception as e:
                    log.warning("motor enable failed: %r", e)
                break
            except Exception as e:
                last_error = e
                self.mini = None
                if attempt < attempts:
                    log.warning("daemon not ready (attempt %d/%d: %r); retrying", attempt, attempts, e)
                    import time

                    time.sleep(retry_delay_s)
        else:
            log.warning("Reachy Mini not connected (%r); robot tools will report it", last_error)
        if self.journal is not None:
            self.journal.write(J.ROBOT_CONNECTION, connected=self.connected, host=self.config.reachy_host)
        return self.connected

    def disconnect(self) -> None:
        mini, self.mini = self.mini, None
        if mini is None:
            return
        try:
            mini.__exit__(None, None, None)
        except Exception as e:
            log.warning("robot disconnect: %r", e)
