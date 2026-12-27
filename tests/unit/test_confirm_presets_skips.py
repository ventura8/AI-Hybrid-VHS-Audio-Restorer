"""An input the app skips ("nothing to restore") is recorded as skipped, never as a failed render."""

import json
from pathlib import Path
from types import SimpleNamespace

from scripts import confirm_presets_skips as skips
from scripts import confirm_two_pass_presets as driver

SKIP = "  [Skip] {}.mkv: its audio decodes to only 0.023 s (at most 0.1 s; a truncated or cut-down file); nothing to restore\n"


def _ctx(tmp_path):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for name in ("a", "b"):
        (src / f"{name}.mkv").write_bytes(b"x")
    lines = []
    return SimpleNamespace(python="python", night=tmp_path, work=tmp_path, render_failures=[], render_skips={}, log=lines.append), lines


def _fake_run(outputs, skipped, code=1):
    """A `run` that writes outputs for `outputs`, skip lines for `skipped`, and exits `code`."""

    def run(*args, **_kwargs):
        cwd, out = args[2], args[3]
        for name in outputs:
            (Path(cwd) / f"{name}{driver.SUFFIX}.mkv").write_bytes(b"y")
        with open(out, "a", encoding="utf-8") as handle:
            handle.writelines(SKIP.format(name) for name in skipped)
        return code

    return run


def test_a_skipped_input_is_counted_not_failed(monkeypatch, tmp_path):
    ctx, lines = _ctx(tmp_path)
    folder = tmp_path / "cand"
    batches = []

    def run(context, command, cwd, out, **kwargs):
        batches.append(command[2:])
        skip = ["b"] if "b.mkv" in command else []
        outputs = ["a"] if "a.mkv" in command else []
        return _fake_run(outputs, skip, int(bool(skip)))(context, command, cwd, out, **kwargs)

    monkeypatch.setattr(driver, "run", run)
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a", "b"])
    assert not ctx.render_failures
    assert ctx.render_skips == {"cand": ["b"]}
    assert json.loads((tmp_path / "render_skips.json").read_text(encoding="utf-8")) == {"cand": ["b"]}
    driver.stop_on_render_failures(ctx)
    assert any("1 input(s) skipped" in line for line in lines)
    _check_retry(tmp_path, folder, batches)


def _check_retry(tmp_path, folder, batches):
    fresh, _ = _ctx(tmp_path)
    driver.render_folder(fresh, folder, tmp_path, "cfg", ["a", "b"])
    assert batches == [["a.mkv", "b.mkv"], ["a.mkv"], ["b.mkv"]]
    assert driver.first_output(folder, "a").read_bytes() == b"y"
    assert driver.first_output(folder, "b") is None
    assert not fresh.render_failures


def test_failed_retry_after_a_skip_leaves_written_output_pending(monkeypatch, tmp_path):
    ctx, _ = _ctx(tmp_path)
    monkeypatch.setattr(driver, "run", _fake_run(["a"], ["b"]))
    driver.render_folder(ctx, tmp_path / "cand", tmp_path, "cfg", ["a", "b"])
    assert ctx.render_failures == ["cand"]
    assert driver.first_output(tmp_path / "cand", "a") is None


def test_a_missing_output_without_a_skip_line_stays_a_failure(monkeypatch, tmp_path):
    ctx, _ = _ctx(tmp_path)
    monkeypatch.setattr(driver, "run", _fake_run([], ["b"]))
    driver.render_folder(ctx, tmp_path / "cand", tmp_path, "cfg", ["a", "b"])
    assert ctx.render_failures == ["cand"]
    assert not ctx.render_skips


def test_a_failing_exit_with_every_output_present_stays_a_failure(monkeypatch, tmp_path):
    ctx, _ = _ctx(tmp_path)
    monkeypatch.setattr(driver, "run", _fake_run(["a", "b"], []))
    driver.render_folder(ctx, tmp_path / "cand", tmp_path, "cfg", ["a", "b"])
    assert ctx.render_failures == ["cand"]


def test_a_clean_render_records_nothing(monkeypatch, tmp_path):
    ctx, lines = _ctx(tmp_path)
    monkeypatch.setattr(driver, "run", _fake_run(["a", "b"], [], code=0))
    driver.render_folder(ctx, tmp_path / "cand", tmp_path, "cfg", ["a", "b"])
    skips.report(ctx)
    assert not ctx.render_failures
    assert not ctx.render_skips
    assert not [line for line in lines if "skipped" in line]


def test_skipped_names_reads_only_the_named_inputs_skip_lines(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(SKIP.format("ab") + "  [Skip] b.mkv: some other refusal\n", encoding="utf-8")
    assert skips.skipped_names(log, ["a", "ab", "b"]) == ["ab"]
    assert skips.skipped_names(tmp_path / "none.log", ["a"]) == []


def test_report_tolerates_a_context_without_skips():
    lines = []
    skips.report(SimpleNamespace(log=lines.append))
    assert not lines
