from shell.volume_persist import load_gain, save_gain


def test_save_and_load_roundtrip(tmp_path):
    assert save_gain(tmp_path, 7.5) is True
    assert load_gain(tmp_path, 6.5) == 7.5


def test_load_falls_back_when_missing_or_out_of_range(tmp_path):
    assert load_gain(tmp_path, 6.5) == 6.5
    assert save_gain(tmp_path, 99.0) is False
    assert save_gain(tmp_path, -1.0) is False
    (tmp_path / "volume.json").write_text('{"gain": 99.0}')
    assert load_gain(tmp_path, 6.5) == 6.5
    (tmp_path / "volume.json").write_text("not json")
    assert load_gain(tmp_path, 6.5) == 6.5
