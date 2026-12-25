"""Two-pass incumbent gate: the late import, the short groups' cluster gate and the own-span trim."""

from types import SimpleNamespace

from modules import two_pass
from modules import two_pass_incumbent as inc


def test_tp_returns_two_pass_module():
    """`_tp` hands back `modules.two_pass` itself."""

    assert inc._tp() is two_pass


def test_gate_short_judges_pending_clusters_then_resolves(monkeypatch):
    """Only the pending groups are clustered; each cluster is gated, then the whole-file check resolves."""
    done = SimpleNamespace(pending=False)
    first, second = SimpleNamespace(pending=True), SimpleNamespace(pending=True)
    seen = {}
    monkeypatch.setattr(inc.two_pass_cluster, "clusters", lambda pending: seen.setdefault("pending", pending) and {0: pending})
    monkeypatch.setattr(inc, "_gate_cluster", lambda members, *rest: seen.setdefault("gated", (members, rest)))
    monkeypatch.setattr(inc.two_pass_whole_gate, "resolve", lambda groups, incumbent, rate: seen.setdefault("resolved", (groups, rate)))
    groups = [done, first, second]
    inc._gate_short(groups, "orig", "held", 48000)
    assert seen["pending"] == [first, second]
    assert seen["gated"] == ([first, second], ("orig", "held", 48000))
    assert seen["resolved"] == (groups, 48000)


def test_judged_files_trims_to_own_span(monkeypatch, tmp_path):
    """With `two_pass_judge_own_span` the ear reads the files trimmed under the folder's `own`."""
    monkeypatch.setattr(inc.cfg, "TWO_PASS_JUDGE_OWN_SPAN", True)
    calls = []

    def own_files(group, source, files, folder, rate):
        calls.append((group, source, files, folder, rate))
        return "trimmed", {"a": "b"}

    monkeypatch.setattr(inc.two_pass_cluster, "own_files", own_files)
    result = inc.judged_files("g", "src", {"x": "y"}, tmp_path, 44100)
    assert result == ("trimmed", {"a": "b"})
    assert calls == [("g", "src", {"x": "y"}, tmp_path / "own", 44100)]


def test_judged_files_untrimmed_when_off(monkeypatch, tmp_path):
    """Without the switch the files pass through untouched."""
    monkeypatch.setattr(inc.cfg, "TWO_PASS_JUDGE_OWN_SPAN", False)
    assert inc.judged_files("g", "src", {"x": "y"}, tmp_path, 44100) == ("src", {"x": "y"})


def test_gate_cluster_applies_shared_choice(monkeypatch, tmp_path):
    """Each member is cut from the incumbent, takes the cluster's one choice and leaves the pending list."""
    members = [SimpleNamespace(pending=True, source=tmp_path / name / "src.wav") for name in ("a", "b")]
    held = SimpleNamespace(path=tmp_path / "held.wav")
    monkeypatch.setattr(inc, "cut_incumbent", lambda path, member, out, rate: out)
    monkeypatch.setattr(inc.two_pass_cluster, "judge_cluster", lambda *args: "cathar")
    applied = []
    monkeypatch.setattr(inc, "apply_choice", lambda member, choice, span, incumbent: applied.append((choice, span, incumbent)))
    inc._gate_cluster(members, "orig", held, 48000)
    assert applied == [("cathar", tmp_path / name / "incumbent.wav", held) for name in ("a", "b")]
    assert not any(member.pending for member in members)
