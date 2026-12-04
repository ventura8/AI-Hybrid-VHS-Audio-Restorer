"""scripts/replay_mains_family: the `family` vote replayed on a MAINS_VOTE_RATES.csv's own readings."""

from scripts import replay_mains_family as replay

HEADER = "set,clip,sr,dur_s,crt,head,head_free,head_family,exc50,exc60,detect_family,cls,error\n"
ROWS = [
    "ia,a,44100,20,0.0,50.0,50.0,50,1.5,6.84,60,wrong_family,",
    "ia,b,44100,20,15734.0,120.0,120.0,60,6.55,6.3,50,wrong_family,",
    "ia,c,44100,20,15625.0,50.0,50.0,50,3.1,2.0,0,noise_fire,",
    "ia,d,44100,20,0.0,0.0,0.0,0,8.0,1.0,50,no_fire_missed,",
    "ia,e,44100,20,0.0,60.0,60.0,60,1.0,9.0,50,agree,",
    "ia,f,44100,20,0.0,60.0,60.0,60,1.0,9.0,60,agree,boom",
]


def _csv(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    return path


def test_the_replay_tallies_each_class(tmp_path, capsys):
    """Wrong families are corrected, noise fires dropped, a missed hum stays unnotched, errored rows are skipped."""
    replay.main([str(_csv(tmp_path))])
    out = capsys.readouterr().out
    assert "| wrong_family | 0 | 2 | 0 |" in out
    assert "| noise_fire | 1 | 0 | 0 |" in out
    assert "| no_fire_missed | 1 | 0 | 0 |" in out
    assert "| agree | 0 | 0 | 1 |" in out
