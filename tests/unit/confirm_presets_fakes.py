"""A fake machine for the two-pass preset confirmation driver's tests: its subprocess calls and its roots."""

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_two_pass_presets as driver
from scripts import score_reference

NIGHT = {
    "000_tape": "E:/tapes/tape.mp4",
    "001_tata": "E:/tapes/tata.mp4",
    "018_one": "E:/ia/one.mp4",
    "019_two": "E:/ia/two.mp4",
}
AGGREGATE = {"dsp.hiss_pump_db": {"output": {"median": 1.0}}}


class FakeMachine:
    """Answers the driver's subprocess calls: git, ffmpeg, the app, tune_restoration, the scorers and pass 1."""

    def __init__(self, world, differ=False):
        self.world, self.differ, self.calls = world, differ, []

    def __call__(self, cmd, **kwargs):
        cmd = [str(part) for part in cmd]
        self.calls.append(cmd)
        for key, handler in self.HANDLERS:
            if any(key in part for part in cmd):
                return handler(self, cmd, kwargs)
        return SimpleNamespace(returncode=0, stdout="")

    def git(self, cmd, _kwargs):
        if "ls-tree" in cmd:
            return SimpleNamespace(returncode=0, stdout="100644 blob abc\tmodules/a.py\n")
        return SimpleNamespace(returncode=0, stdout="zzz\n" if self.differ else "abc\n")

    def ffmpeg(self, cmd, _kwargs):
        source = Path(cmd[cmd.index("-i") + 1])
        if cmd[-1] == "-":
            return SimpleNamespace(returncode=0, stdout=source.read_bytes())
        Path(cmd[-1]).write_bytes(b"wav")
        return SimpleNamespace(returncode=0, stdout=b"")

    def app(self, cmd, kwargs):
        cathar = 'process_mode: "cathar"' in (Path(kwargs["cwd"]) / "config.yaml").read_text(encoding="utf-8")
        suffix = "_Cathar_Cleaned" if cathar else "_Auto_Cleaned"
        for name in cmd[2:]:
            (Path(kwargs["cwd"]) / f"{Path(name).stem}{suffix}.mkv").write_bytes(b"audio")
        return SimpleNamespace(returncode=0)

    def tune(self, cmd, _kwargs):
        name, grid = cmd[cmd.index("--name") + 1], Path(cmd[cmd.index("--grid") + 1])
        target = self.world["incumbent"] / "experiments" / f"tune_{name}"
        engine, spec = next(iter(yaml.safe_load(grid.read_text(encoding="utf-8"))["engines"].items()))
        folder = target / "runs" / f"{engine}__{grid.stem[len('grid_'):]}" / "excerpts"
        folder.mkdir(parents=True, exist_ok=True)
        for row in json.loads((target / "manifest.json").read_text(encoding="utf-8"))["excerpts"]:
            stem, suffix = Path(row["excerpt"]).stem, Path(row["excerpt"]).suffix
            (folder / f"{stem}{spec['suffix']}{suffix}").write_bytes(b"audio")
        return SimpleNamespace(returncode=0)

    def validate(self, cmd, _kwargs):
        report = Path(cmd[cmd.index("--report") + 1])
        variants = {label: {"aggregate": AGGREGATE, "alignment": {"status": "ok"}} for label in ("S", "P")}
        report.write_text(json.dumps({"variants": variants}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def scenes(self, cmd, _kwargs):
        record, listing = Path(cmd[-3]), Path(cmd[-1])
        stems = [Path(line).stem for line in listing.read_text(encoding="utf-8").splitlines()]
        record.write_text(json.dumps({stem: 1 if stem.startswith("one") else 2 for stem in stems}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    HANDLERS = (
        ("scenes", scenes),
        ("git", git),
        ("ffmpeg", ffmpeg),
        ("restore_audio_hybrid.py", app),
        ("tune_restoration.py", tune),
        ("validate_restoration.py", validate),
    )


def build_world(tmp_path):
    """A fake incumbent checkout, overnight test and work root under `tmp_path`."""
    incumbent, night, work = tmp_path / "main", tmp_path / "night", tmp_path / "work"
    (night / "src").mkdir(parents=True)
    (night / "fix").mkdir()
    (night / "new").mkdir()
    (night / "inputs.json").write_text(json.dumps(NIGHT), encoding="utf-8")
    for name in NIGHT:
        (night / "src" / f"{name}.mkv").write_bytes(b"source")
    (night / "fix" / "000_tape_Auto_Cleaned.mkv").write_bytes(b"audio")
    (night / "new" / "018_one_Auto_Cleaned.mkv").write_bytes(b"audio")
    (night / "new" / "019_two_Auto_Cleaned.mkv").write_bytes(b"audio")
    incumbent.mkdir()
    # The one-scene skip these tests follow exists only with the key off; test_confirm_one_scene_regions.py turns it on.
    settings = "process_mode: auto\ntwo_pass_candidates: []\ntwo_pass_one_scene_regions: false\n"
    (incumbent / "config.yaml").write_text(settings, encoding="utf-8")
    (incumbent / "scripts" / "tune_grids").mkdir(parents=True)
    (incumbent / driver.GRID_REL).write_text((driver.REPO / driver.GRID_REL).read_text(encoding="utf-8"), encoding="utf-8")
    for kind, rows in (("ia", ["one.mkv", "two.mkv"]), ("rv2", ["one.mkv", "mid00azimuthm15.mkv"])):
        source = incumbent / "experiments" / f"tune_{driver.SOURCES[kind]}"
        (source / "excerpts").mkdir(parents=True)
        excerpts = [{"excerpt": row, "source_wav": row.replace(".mkv", ".src.wav")} for row in rows]
        (source / "manifest.json").write_text(json.dumps({"tapes_dir": "x", "excerpts": excerpts}), encoding="utf-8")
        for row in excerpts:
            (source / "excerpts" / row["excerpt"]).write_bytes(b"clip")
    (incumbent / "artifacts" / "realistic-v2" / "en").mkdir(parents=True)
    (incumbent / "artifacts" / "realistic-v2" / "en" / "mid00_azimuth_m15_target.wav").write_bytes(b"t")
    return {"incumbent": incumbent, "night": night, "work": work}


def fake_run(monkeypatch, handler):
    """Routes the driver's subprocess.run to `handler`, with git and ffmpeg resolved to fixed paths."""
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(driver.subprocess, "run", handler)
    return handler


def run_driver(world, monkeypatch, args):
    """main() for preset `apl_v10` on the fake machine with the world's roots and `args`; returns the machine."""
    machine = FakeMachine(world, False)
    fake_run(monkeypatch, machine)
    monkeypatch.setattr(
        score_reference,
        "score_pair",
        lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0, "alignment": {"status": "ok"}},
    )
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "IDLE_RECHECK_S", 0)
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    roots = ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    driver.main(["apl_v10", *roots, *args])
    return machine
