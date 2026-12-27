"""The joined realistic-v2 builder on a small fake realistic-v2 set: plan, audio, manifests, the one-scene drop."""

import json

import numpy as np
import soundfile as sf

from scripts import make_realistic_joined_v2 as joined

RATE = 8000
NAMES = ["mid00_speech_m09", "mid00_speech_m24", "mid00_speech_m12", "mid00_speech_m18", "mid00_musiconly_m09", "mid00_azimuth_m15"]


def _source(tmp_path):
    source = tmp_path / "rv2"
    (source / "en").mkdir(parents=True)
    rows = []
    for index, name in enumerate(NAMES):
        shape = (RATE, 2) if name.endswith("azimuth_m15") else (RATE,)
        row = {"name": name, "defects": ["tape_noise"], "music": "music" in name, "sample_rate": RATE, "frames": RATE}
        for role, key in joined.ROLES.items():
            sf.write(source / "en" / f"{name}_{role}.wav", np.full(shape, index / 10, np.float32), RATE, subtype="FLOAT")
            row[key] = f"{name}_{role}.wav"
        rows.append(row)
    (source / "manifest.json").write_text(json.dumps({"sample_rate": RATE, "languages": {"en": rows}}), encoding="utf-8")
    return source


def _fake_tools(monkeypatch):
    monkeypatch.setattr(joined, "write_tape", lambda wav, video: video.write_bytes(wav.read_bytes()) or video)

    def whole_row(clip, slug, excerpts_dir):
        (excerpts_dir / f"{slug}.mkv").write_bytes(clip.read_bytes())
        (excerpts_dir / f"{slug}.src.wav").write_bytes(b"w")
        return {"tape": clip.name, "slug": slug, "excerpt": f"{slug}.mkv", "source_wav": f"{slug}.src.wav"}

    monkeypatch.setattr(joined.tune_restoration, "_whole_row", whole_row)


def test_the_plan_is_deterministic_and_keeps_only_present_parts():
    plan = joined.plan_joins(NAMES, seed=1)
    assert plan == joined.plan_joins(NAMES, seed=1)
    assert [kind for _name, kind, _parts in plan] == ["hiss", "hiss", "prog", "defect"]
    assert plan[0] == ("join00_hiss", "hiss", ["mid00_speech_m09", "mid00_speech_m24"])
    assert plan[-1][2][1] == "mid00_azimuth_m15"
    assert plan[-1][2][0] in {f"mid00_speech_{m}" for m in joined.PLAIN_MARGINS}


def test_defect_names_leave_out_the_programme_classes():
    assert joined.defect_names(NAMES) == ["mid00_azimuth_m15"]


def test_join_audio_widens_a_mono_part():
    out = joined.join_audio([np.ones(3, np.float32), np.zeros((2, 2), np.float32)])
    assert out.shape == (5, 2)
    assert out[:3].tolist() == [[1, 1]] * 3
    assert joined.join_audio([np.ones(2), np.ones(2)]).shape == (4,)


def test_build_writes_every_role_and_both_manifests(tmp_path, monkeypatch):
    _fake_tools(monkeypatch)
    out = tmp_path / "joined"
    manifest = joined.build(_source(tmp_path), out, seed=1)
    fixtures = manifest["languages"]["en"]
    assert len(fixtures) == 4
    assert fixtures[0]["frames"] == 2 * RATE
    assert fixtures[2]["music"]
    target, _rate = sf.read(out / "en" / "join00_hiss_target.wav", dtype="float32")
    assert target[0] == 0.0
    assert target[-1] == np.float32(0.1)
    defect, _rate = sf.read(out / "en" / fixtures[-1]["degraded"])
    assert defect.shape == (2 * RATE, 2)
    tune = json.loads((out / "tune" / "manifest.json").read_text(encoding="utf-8"))
    assert tune["excerpts"][0]["excerpt"] == "join00hiss.mkv"
    assert tune["whole"]


def test_main_drops_the_joins_that_read_one_scene(tmp_path, monkeypatch, capsys):
    _fake_tools(monkeypatch)
    out = tmp_path / "joined"
    argv = ["--source", str(_source(tmp_path)), "--out", str(out), "--seed", "1", "--drop-one-scene"]
    joined.main(argv, counter=lambda video, cache: 1 if "prog" in video.stem else 2)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report == {"scenes": {"1": 1, "2": 3}, "dropped": ["join02_prog"]}
    manifest = (out / "manifest.json").read_text(encoding="utf-8")
    scenes = json.loads((out / "scenes.json").read_text(encoding="utf-8"))
    assert ("join02_prog" in manifest, list(out.rglob("join02*")), scenes["join02_prog"]) == (False, [], 1)


def test_main_without_the_drop_only_builds(tmp_path, monkeypatch, capsys):
    _fake_tools(monkeypatch)
    joined.main(["--source", str(_source(tmp_path)), "--out", str(tmp_path / "j"), "--seed", "1"])
    assert capsys.readouterr().out.startswith("4 joined fixtures")


def test_distribution_counts_errors_apart():
    assert joined.distribution({"a": 2, "b": 2, "c": "error x"}) == {2: 2, "error x": 1}
