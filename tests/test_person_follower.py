"""Hardware-free unit tests for shell/vision/person_follower.py and follow/peekaboo guards."""

from __future__ import annotations

import pytest

from shell.motion.owner import MotionOwner
from shell.vision.person_follower import PersonFollower


class FakeCamera:
    def __init__(self, frame=None):
        self._frame = frame

    def latest(self):
        return self._frame


class FakeTracker:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame):
        return list(self.detections)

    def identify(self, emb, threshold=0.35):
        return emb if isinstance(emb, str) else None


class FakeFaces:
    def __init__(self, tracker):
        self._tracker = tracker

    def get(self):
        return self._tracker


class FakeRobot:
    connected = True
    mini = None


def test_follower_turns_right_and_transfers_excess_to_body_yaw(journal):
    motion = MotionOwner(FakeRobot(), journal, hz=50.0)
    # Face far to the right of frame (cx=0.85) -> negative head yaw, then base rotation
    tracker = FakeTracker([{"center": (0.85, 0.5), "embedding": "David"}])
    follower = PersonFollower(
        FakeCamera(frame="img"),
        motion,
        FakeFaces(tracker),
        journal=journal,
        max_body_yaw_deg=60.0,
    )
    assert follower.tick() is False  # off by default
    follower.set_enabled(True)
    for _ in range(8):
        assert follower.tick() is True
    assert motion.gaze_target_yaw_deg < 0.0
    assert motion.body_yaw_deg < 0.0  # turned base right safely
    assert motion.body_yaw_deg >= -60.0


def test_follower_respects_deadband_and_person_filter(journal):
    motion = MotionOwner(FakeRobot(), journal, hz=50.0)
    tracker = FakeTracker(
        [
            {"center": (0.52, 0.50), "embedding": "Maya"},
            {"center": (0.20, 0.50), "embedding": "David"},
        ]
    )
    follower = PersonFollower(FakeCamera(frame="img"), motion, FakeFaces(tracker), journal=journal)
    # Targeting Maya (inside deadband): yaw stays ~0
    follower.set_enabled(True, person="Maya")
    assert follower.tick() is True
    assert motion.gaze_target_yaw_deg == 0.0
    # Targeting David (far left, cx=0.20): turns LEFT (+yaw)
    follower.set_enabled(True, person="David")
    assert follower.tick() is True
    assert motion.gaze_target_yaw_deg > 0.0


def test_body_yaw_clamped_and_reset_on_center(journal):
    motion = MotionOwner(FakeRobot(), journal, hz=50.0)
    assert motion.set_body_yaw(180.0) == 60.0
    assert motion.body_yaw_deg == pytest.approx(60.0)
    motion.center()
    assert motion.body_yaw_deg == 0.0


def test_peekaboo_cooldown_blocks_retry_storm(journal):
    from shell.robot_tools import make_motion_handlers

    class FakeMotion:
        sleeping = False

        def wake(self):
            return False

        def exclusive(self, name, fn):
            return True

    now = [10.0]
    handlers = make_motion_handlers(FakeRobot(), FakeMotion(), clock=lambda: now[0])
    assert handlers["peekaboo"]()["ok"] is True
    second = handlers["peekaboo"]()
    assert second["ok"] is False
    assert second["retry"] is False
    now[0] += 6.0
    assert handlers["peekaboo"]()["ok"] is True
