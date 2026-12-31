"""Hardware-free unit tests for shell/vision/face_greeter.py."""

from __future__ import annotations

import json
from pathlib import Path

from shell.vision.face_greeter import FaceGreeter


class FakeCamera:
    def __init__(self, frame=None):
        self._frame = frame

    def latest(self):
        return self._frame


class FakeTracker:
    def __init__(self, known_faces, detections):
        self.known_faces = known_faces
        self.detections = detections

    def detect(self, frame):
        return list(self.detections)

    def identify(self, emb, threshold=0.35):
        return emb if emb in self.known_faces else None


class FakeFaces:
    def __init__(self, tracker=None):
        self._tracker = tracker
        self.get_calls = 0

    def get(self):
        self.get_calls += 1
        return self._tracker


def test_inert_without_known_faces(tmp_path: Path, journal):
    faces = FakeFaces()
    greeted: list[str] = []
    fg = FaceGreeter(
        FakeCamera(frame="img"),
        faces,
        on_recognized=greeted.append,
        journal=journal,
        known_faces_path=tmp_path / "known_faces.json",
    )
    assert fg.tick() == []
    assert faces.get_calls == 0
    assert greeted == []


def test_confirms_consecutive_hits_and_respects_cooldown(tmp_path: Path, journal):
    kf = tmp_path / "known_faces.json"
    kf.write_text(json.dumps({"David": [1.0, 0.0]}))
    tracker = FakeTracker({"David": [1.0]}, [{"embedding": "David"}])
    faces = FakeFaces(tracker)
    now = [100.0]
    greeted: list[str] = []
    fg = FaceGreeter(
        FakeCamera(frame="img"),
        faces,
        on_recognized=greeted.append,
        journal=journal,
        known_faces_path=kf,
        confirm_hits=2,
        cooldown_s=60.0,
        clock=lambda: now[0],
    )
    # First hit builds streak, does not greet yet
    assert fg.tick() == []
    # Second consecutive hit greets
    assert fg.tick() == ["David"]
    assert greeted == ["David"]
    # Within cooldown: suppressed
    now[0] += 30.0
    assert fg.tick() == []
    # After cooldown expires: greets again
    now[0] += 35.0
    assert fg.tick() == ["David"]
    assert greeted == ["David", "David"]


def test_resets_streak_when_paused(tmp_path: Path, journal):
    kf = tmp_path / "known_faces.json"
    kf.write_text(json.dumps({"Maya": [1.0]}))
    tracker = FakeTracker({"Maya": [1.0]}, [{"embedding": "Maya"}])
    faces = FakeFaces(tracker)
    active = [True]
    greeted: list[str] = []
    fg = FaceGreeter(
        FakeCamera(frame="img"),
        faces,
        on_recognized=greeted.append,
        journal=journal,
        known_faces_path=kf,
        confirm_hits=2,
        should_run=lambda: active[0],
    )
    assert fg.tick() == []
    active[0] = False
    assert fg.tick() == []
    active[0] = True
    # Streak was cleared while paused, so needs 2 hits again
    assert fg.tick() == []
    assert fg.tick() == ["Maya"]


def test_greets_two_people_in_one_frame(tmp_path: Path, journal):
    kf = tmp_path / "known_faces.json"
    kf.write_text(json.dumps({"Timmy": [1.0], "Forrest": [2.0]}))
    tracker = FakeTracker(
        {"Timmy": [1.0], "Forrest": [2.0]},
        [{"embedding": "Timmy"}, {"embedding": "Forrest"}],
    )
    greeted: list[str] = []
    fg = FaceGreeter(
        FakeCamera(frame="img"),
        FakeFaces(tracker),
        on_recognized=greeted.append,
        journal=journal,
        known_faces_path=kf,
        confirm_hits=2,
    )
    assert fg.tick() == []
    assert sorted(fg.tick()) == ["Forrest", "Timmy"]
    assert sorted(greeted) == ["Forrest", "Timmy"]
