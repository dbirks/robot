from shell.voice_persist import load_voice, save_voice


def test_save_and_load_roundtrip(tmp_path):
    assert save_voice(tmp_path, "little-my-90s") is True
    assert load_voice(tmp_path, "hayley") == "little-my-90s"


def test_load_falls_back_when_missing_or_unknown(tmp_path):
    assert load_voice(tmp_path, "hayley") == "hayley"
    assert save_voice(tmp_path, "not-a-voice") is False
    assert load_voice(tmp_path, "hayley") == "hayley"
    (tmp_path / "voice.json").write_text('{"voice": "bogus"}')
    assert load_voice(tmp_path, "hayley") == "hayley"
    (tmp_path / "voice.json").write_text("not json")
    assert load_voice(tmp_path, "hayley") == "hayley"
