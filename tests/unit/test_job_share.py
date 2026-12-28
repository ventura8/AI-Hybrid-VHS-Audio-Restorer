"""Two-pass job share of identical cathar, ffmpeg and neural work."""

from pathlib import Path

from modules import cathar, cathar_job_share, processing, processing_job_share
from modules import two_pass_stage_share as share


def test_identical_cathar_step_runs_once(tmp_path, monkeypatch):
    calls = []
    source = tmp_path / "in.wav"
    source.write_bytes(b"cathar-in")
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"

    def produce(cmd_args, input_wav, output_wav, *_rest):
        calls.append(str(output_wav))
        Path(output_wav).write_bytes(b"cathar-out")
        return Path(output_wav)

    monkeypatch.setattr(cathar, "_cathar_step_now", produce)
    spec = ("Dewind", "Cathar Dewind", None, cathar._run_whole_file)
    with share.job(tmp_path):
        cathar_job_share.shared_step(["dewind"], source, first, spec)
        cathar_job_share.shared_step(["dewind"], source, second, spec)
    assert first.read_bytes() == second.read_bytes() == b"cathar-out"
    assert calls == [str(first)]
    assert first.with_suffix(".json").is_file()
    assert second.with_suffix(".json").is_file()


def test_identical_ffmpeg_runs_once(tmp_path, monkeypatch):
    calls = []
    source = tmp_path / "in.wav"
    source.write_bytes(b"ff-in")
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"

    def produce(_input, output, *_rest):
        calls.append(str(output))
        Path(output).write_bytes(b"ff-out")
        return Path(output)

    monkeypatch.setattr(processing, "_dsp_filter_now", produce)
    with share.job(tmp_path):
        processing_job_share.shared_ffmpeg(source, first, "highpass=f=20", "hp", None, 44100, 1)
        processing_job_share.shared_ffmpeg(source, second, "highpass=f=20", "hp", None, 44100, 1)
    assert first.read_bytes() == second.read_bytes() == b"ff-out"
    assert calls == [str(first)]


def test_identical_noiseprint_runs_once(tmp_path, monkeypatch):
    calls = []
    source = tmp_path / "in.wav"
    source.write_bytes(b"np-in")
    first, second = tmp_path / "a.json", tmp_path / "b.json"

    def produce(_input, _folder, spec):
        calls.append(1)
        Path(spec[3]).write_text("{}", encoding="utf-8")
        return Path(spec[3])

    monkeypatch.setattr(cathar, "_noiseprint_now", produce)
    with share.job(tmp_path):
        cathar_job_share.shared_noiseprint(source, tmp_path, (4.0, False, False, first))
        cathar_job_share.shared_noiseprint(source, tmp_path, (4.0, False, False, second))
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8") == "{}"
    assert calls == [1]


def test_cathar_share_tells_runner_partials_apart(tmp_path, monkeypatch):
    import functools

    calls = []
    source = tmp_path / "in.wav"
    source.write_bytes(b"cathar-in")

    def produce(cmd_args, input_wav, output_wav, *_rest):
        calls.append(str(output_wav))
        Path(output_wav).write_bytes(b"cathar-out")
        return Path(output_wav)

    def runner(*_a, **_k):
        return None

    monkeypatch.setattr(cathar, "_cathar_step_now", produce)
    first = functools.partial(runner, chunk_s=1.0)
    second = functools.partial(runner, chunk_s=2.0)
    with share.job(tmp_path):
        cathar_job_share.shared_step(["declip"], source, tmp_path / "a.wav", ("Declip", "d", None, first))
        cathar_job_share.shared_step(["declip"], source, tmp_path / "b.wav", ("Declip", "d", None, second))
    assert calls == [str(tmp_path / "a.wav"), str(tmp_path / "b.wav")]


def test_share_args_digest_a_noiseprint_path(tmp_path):
    printed = tmp_path / "noise.np.json"
    printed.write_text("{}", encoding="utf-8")
    with share.job(tmp_path):
        keyed = cathar_job_share._share_args(share, ["denoise", "--noiseprint", str(printed)])
    assert keyed[0] == "denoise"
    assert keyed[2] == share.file_digest(printed)
