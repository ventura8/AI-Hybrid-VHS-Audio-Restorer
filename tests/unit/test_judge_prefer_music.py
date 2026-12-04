"""`ear_judge_prefer_music`: off ranks on the first verdict's route (v1.5.0's picks); on, on a passing one's."""

from modules import stage_cache_key, two_pass_stamps
from modules.ear import judge


def _spy(monkeypatch):
    seen = []
    monkeypatch.setattr(judge, "_common_scores", lambda passing, music: seen.append(music) or {})
    return seen


def test_prefer_ranks_on_a_read_verdicts_route(monkeypatch):
    """On: the music flag comes from a passing verdict (the default's), not the dict's first entry, which went unread."""
    seen = _spy(monkeypatch)
    read = judge.Verdict(readings={"x": 1.0}, distance=1.0, music=True)
    verdicts = {"unread": judge.Verdict(), "cathar": read, "apl": judge.Verdict(readings={"x": 1.0}, distance=2.0, music=True)}
    assert judge.prefer(verdicts, "apl", True) == "apl"
    assert judge.prefer({"unread": judge.Verdict(), "cathar": read}, "unread", True) == "cathar"
    assert seen == [True, True]


def test_off_keeps_the_first_verdicts_route(monkeypatch):
    """Off (the default): the first verdict's flag, as before the switch, whatever the default."""
    seen = _spy(monkeypatch)
    apl = judge.Verdict(readings={"x": 1.0}, distance=2.0, music=False)
    cathar = judge.Verdict(readings={"x": 1.0}, distance=1.0, music=True)
    judge.prefer({"apl": apl, "cathar": cathar}, "cathar")
    judge.prefer({"apl": apl, "cathar": cathar}, "cathar", False)
    judge.prefer({"apl": apl, "cathar": cathar}, "cathar", True)
    assert seen == [False, False, True]


def test_the_key_moves_no_render():
    """The switch picks among renders: out of the resume digest and out of the stage-cache key."""
    assert "ear_judge_prefer_music" in two_pass_stamps.NON_RENDER_KEYS
    assert "ear_judge_prefer_music" in stage_cache_key.POST_NEURAL_CONFIG_KEYS
