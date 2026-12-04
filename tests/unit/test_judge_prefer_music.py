"""Review fix of 2026-12-03: `prefer` ranks on a read verdict's route, the default's when it passes."""

from modules.ear import judge


def test_prefer_ranks_on_a_read_verdicts_route(monkeypatch):
    """The music flag comes from a passing verdict (the default's), not the dict's first entry, which went unread."""
    seen = []
    monkeypatch.setattr(judge, "_common_scores", lambda passing, music: seen.append(music) or {})
    read = judge.Verdict(readings={"x": 1.0}, distance=1.0, music=True)
    verdicts = {"unread": judge.Verdict(), "cathar": read, "apl": judge.Verdict(readings={"x": 1.0}, distance=2.0, music=True)}
    assert judge.prefer(verdicts, "apl") == "apl"
    assert judge.prefer({"unread": judge.Verdict(), "cathar": read}, "unread") == "cathar"
    assert seen == [True, True]
