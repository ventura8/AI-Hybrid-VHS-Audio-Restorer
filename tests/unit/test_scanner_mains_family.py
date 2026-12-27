"""scanner_mains_vote 'family': the head only triggers; the whole signal's harmonics name the family, notched at its fundamental.

The head (filters._head_mains_vote) fires on noise and its candidates are forced by a line rate the CRT head
search reads off hiss, so a PAL tape read at 15734 Hz can never name its 50 Hz hum. 'family' keeps the head's
vote as the trigger, reads spectral_denoise.harmonic_excess_db at 50 and 60 Hz over the whole analysed
signal, keeps the larger at 6 dB or more, and lets the line rate break only an exact tie.
The notch flows to the pre-conditioning pair, auto_pure_linear's harmonics, cathar's dehum family and
hum_cancel's waiver through the strategy's notch_hz, the one value they all read.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import auto_scanner, cathar, filters, hum_cancel, mains_vote, spectral_denoise

RATE = 44100
VOTE_CONSTANT = "modules.filters.SCANNER_MAINS_VOTE"
FAMILY = "family"
LOG = "modules.mains_vote.log_msg"
READING = "excess_by_family"
NTSC_LINE_HZ = 15734.0
PAL_LINE_HZ = 15625.0


def _series(mains_hz, seconds=10, seed=1, scale=1.0):
    """An eight-harmonic mains series (1/k amplitudes from 0.02 times `scale`) in white noise at 0.01."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * RATE) / RATE
    hum = sum((0.02 * scale / k) * np.sin(2 * np.pi * mains_hz * k * t + k) for k in range(1, 9))
    return (hum + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def _noise(seed, seconds=10):
    """White noise at 0.1."""
    return (0.1 * np.random.default_rng(seed).standard_normal(seconds * RATE)).astype(np.float32)


def _family(signal, line_rate_hz):
    """`_detect_mains_buzz_notch` under 'family', the log silenced."""
    with patch(VOTE_CONSTANT, FAMILY), patch(LOG):
        return filters._detect_mains_buzz_notch(signal, RATE, line_rate_hz)


def test_head_never_reaches_the_family_vote():
    """The default keeps every release's vote: the family reading is not called."""
    with patch.object(mains_vote, "family_notch") as family:
        notch = filters._detect_mains_buzz_notch(_series(50.0), RATE, PAL_LINE_HZ)
    assert (notch, family.called) == (50.0, False)


def _ntsc_head_fire_on_50_hz():
    """The first draw of 49.95 Hz hum (0.005 fundamental) in noise where the NTSC-held head fires, by chance, at 60/120."""
    for seed in range(60):
        signal = _series(49.95, seconds=4, seed=seed, scale=0.25)
        if filters._head_mains_vote(signal, RATE, NTSC_LINE_HZ) > 0:
            return signal
    raise AssertionError("no chance fire")


def test_a_50_hz_hum_read_as_ntsc_is_notched_at_50():
    """49.95 Hz hum with the line rate forced to 15734: the head can only offer 60/120, the family names 50."""
    signal = _ntsc_head_fire_on_50_hz()
    assert filters._head_mains_vote(signal, RATE, NTSC_LINE_HZ) in (60.0, 120.0)
    assert _family(signal, NTSC_LINE_HZ) == 50.0


def test_a_60_hz_hum_read_as_pal_is_notched_at_60():
    """60 Hz hum with the line rate forced to 15625, the PAL-held head firing at 50 or 100, is notched at 60."""
    with patch.object(filters, "_head_mains_vote", return_value=100.0):
        assert _family(_series(60.0), PAL_LINE_HZ) == 60.0


def test_a_second_harmonic_vote_notches_the_fundamental():
    """A 60 Hz series whose head votes 120 is notched at 60 (the pair covers 120)."""
    signal = _series(60.0)
    assert (filters._head_mains_vote(signal, RATE, 0.0), _family(signal, 0.0)) == (120.0, 60.0)


def test_white_noise_with_a_head_fire_keeps_no_notch():
    """A head fire on noise reads under 6 dB at both families and is dropped, with both readings logged."""
    with patch.object(filters, "_head_mains_vote", return_value=60.0), patch(VOTE_CONSTANT, FAMILY), patch(LOG) as log:
        notch = filters._detect_mains_buzz_notch(_noise(5), RATE, NTSC_LINE_HZ)
    assert notch == 0.0
    assert "at 50 / 60 Hz, under 6); no notch." in log.call_args.args[0]


def _short_noise(seed):
    """2 s of white noise at 0.1."""
    return _noise(seed, seconds=2)


def _head_fires(signal):
    """Whether the free head vote notches `signal`."""
    return filters._head_mains_vote(signal, RATE, 0.0) > 0


def _free_family(signal):
    """The family vote with no line rate."""
    return _family(signal, 0.0)


def test_the_head_fires_on_noise_and_the_family_vote_clears_every_fire():
    """The mechanism: over 40 draws of 2 s of white noise the head notches many; the family vote keeps none."""
    fires = list(filter(_head_fires, map(_short_noise, range(40))))
    assert len(fires) >= 10
    assert list(map(_free_family, fires)) == [0.0] * len(fires)


def test_a_head_that_did_not_fire_reads_nothing():
    """No head vote, no notch and no whole-signal reading: the vote never adds a notch."""
    with patch.object(filters, "_head_mains_vote", return_value=0.0), patch.object(mains_vote, READING) as reading:
        assert _family(_series(50.0), 0.0) == 0.0
    assert reading.called is False


def test_the_trigger_is_the_shipped_head_vote():
    """The trigger is the head as shipped, held to the line rate: 'family' adds no notch where 'head' had none."""
    with patch.object(filters, "_head_mains_vote", return_value=0.0) as head:
        _family(_series(50.0), NTSC_LINE_HZ)
    assert head.call_args.args[2] == NTSC_LINE_HZ


@pytest.mark.parametrize(
    "readings, line_rate_hz, expected",
    [
        ({50.0: 9.0, 60.0: 9.0}, NTSC_LINE_HZ, 60.0),
        ({50.0: 9.0, 60.0: 9.0}, PAL_LINE_HZ, 50.0),
        ({50.0: 9.0, 60.0: 9.0}, 0.0, 50.0),
        ({50.0: 6.55, 60.0: 6.30}, NTSC_LINE_HZ, 50.0),
        ({50.0: 6.0, 60.0: 0.0}, 0.0, 50.0),
        ({50.0: 5.99, 60.0: 0.0}, 0.0, 0.0),
        ({50.0: 5.9, 60.0: 5.9}, NTSC_LINE_HZ, 0.0),
    ],
)
def test_the_line_rate_only_breaks_a_tie(readings, line_rate_hz, expected):
    """Only an exact tie goes to the line rate's family (a-e home video's 6.55 / 6.30 under 15734 stays 50); 6 dB is inclusive."""
    with patch.object(mains_vote, READING, return_value=readings), patch(LOG):
        assert mains_vote.family_notch(np.zeros(4), RATE, 100.0, line_rate_hz) == expected


def test_a_corrected_family_is_logged():
    """A head 120 on a 50 Hz tape names both frequencies."""
    with patch.object(mains_vote, READING, return_value={50.0: 9.0, 60.0: 1.0}), patch(LOG) as log:
        mains_vote.family_notch(np.zeros(4), RATE, 120.0)
    assert "the head's 120 Hz corrected to 50 Hz (9.00 dB" in log.call_args.args[0]


def test_the_family_flows_to_every_consumer():
    """A head 120 on 49.95 Hz hum: notch_hz carries 50 to the pre-conditioning pair, cathar's dehum and hum_cancel."""
    head_120 = patch.object(filters, "_head_mains_vote", return_value=120.0)
    with patch(VOTE_CONSTANT, FAMILY), patch(LOG), head_120:
        profile = auto_scanner._extract_profile_from_signal(_series(49.95), RATE)
    notch = profile["notch_hz"]
    graph = filters._precondition_filter_from_config({"highpass_hz": 80, "notch_hz": notch})
    assert notch == 50.0
    assert "f=50.0" in graph
    assert "f=100.0" in graph
    assert cathar._dehum_freq_arg(notch, autodetect=False) == "50"
    assert hum_cancel._scanner_notch_hz({"profile": {"notch_hz": notch}}) == 50.0


def test_one_spectrum_reads_what_harmonic_excess_db_reads():
    """Both families from one Welch spectrum equal the two separate readings."""
    signal = _series(49.95, seconds=4)
    both = mains_vote.excess_by_family(signal, RATE)
    assert both == pytest.approx({hz: spectral_denoise.harmonic_excess_db(signal, RATE, hz) for hz in (50.0, 60.0)})


def test_a_signal_under_one_frame_reads_zero_at_both():
    """Under the 16384-sample frame both readings are 0 dB."""
    assert mains_vote.excess_by_family(np.zeros(100), RATE) == {50.0: 0.0, 60.0: 0.0}


def test_the_tape_readings_decide_inside_tape_family(tmp_path):
    """Inside `tape_family` a group's head fire takes the tape's family, whatever the group's own signal reads."""
    with patch(VOTE_CONSTANT, FAMILY), patch(LOG), patch("modules.utils.log_msg"):
        with patch.object(mains_vote, "_tape_readings", return_value={50.0: 9.0, 60.0: 1.0}):
            with mains_vote.tape_family(tmp_path / "tape.wav"):
                inside = mains_vote.family_notch(_series(60.0), RATE, 120.0)
        outside = mains_vote.family_notch(_series(60.0), RATE, 120.0)
    assert (inside, outside, mains_vote._TAPE_EXCESS) == (50.0, 60.0, {})


def test_tape_family_reads_nothing_outside_the_family_vote(tmp_path):
    """Under 'head' the context reads no audio."""
    with patch.object(mains_vote, "_tape_readings") as readings, mains_vote.tape_family(tmp_path / "tape.wav"):
        pass
    assert readings.called is False


def test_the_tape_readings_come_from_the_scans_analysis_audio(tmp_path):
    """The tape is read as the scan reads it; an unreadable tape gives no readings, so each group reads its own."""
    signal = _series(50.0, seconds=2)
    with patch.object(filters, "_read_audio_for_analysis", return_value=(signal, RATE)):
        assert mains_vote._tape_readings(tmp_path / "t.wav") == mains_vote.excess_by_family(signal, RATE)
    with patch.object(filters, "_read_audio_for_analysis", return_value=(None, None)):
        assert mains_vote._tape_readings(tmp_path / "t.wav") == {}


def test_an_unreadable_tape_is_logged_as_a_fallback(tmp_path):
    """No tape readings: the log says each group reads its own signal."""
    with patch(VOTE_CONSTANT, FAMILY), patch.object(mains_vote, "_tape_readings", return_value={}), patch(LOG) as log:
        with mains_vote.tape_family(tmp_path / "tape.wav"):
            pass
    assert "each group reads its own signal" in log.call_args.args[0]


@pytest.mark.usefixtures("group_engines")
@pytest.mark.parametrize(("time_map", "read_name"), [("wow_warp.npz", "wow.wav"), ("no_map.json", "o.wav")])
def test_two_pass_reads_the_file_the_incumbent_scans(tmp_path, time_map, read_name):
    """run hands tape_family the same file its tape scan and the incumbent read, not a pre-conditioned copy: the
    wow-corrected copy when a scene was corrected (its time map saved beside it), the source itself when none was.
    Parallel pass 2 prepares groups beside the incumbent, so that prepare is stubbed with _pass_two."""
    from contextlib import contextmanager

    from modules import two_pass
    from modules.vhs_segments import Scene, Segmentation

    seen = {}

    @contextmanager
    def _family(path):
        seen["family"] = path
        yield

    def _tape_scan(_mode, path):
        seen["scan"] = path
        return "cathar", None

    def _incumbent(path, *_args):
        seen["incumbent"] = path
        return mock_incumbent

    mock_incumbent = type("Inc", (), {})()
    damage = {"crackle": False, "clipped": False, "dropouts": 0}
    scenes = [Scene(0, 100, "recording", 0, "speech", {}, damage), Scene(100, 200, "recording", 1, "speech", {}, damage)]
    silent = np.zeros(200, dtype=np.float32)
    source = tmp_path / "o.wav"
    corrected = tmp_path / "wow.wav"
    sf.write(str(source), silent, RATE, subtype="FLOAT")
    sf.write(str(corrected), silent, RATE, subtype="FLOAT")
    (tmp_path / time_map).write_bytes(b"")
    expected = tmp_path / read_name
    with (
        patch.object(two_pass, "_segmentation", return_value=Segmentation(RATE, scenes, [])),
        patch.object(two_pass.two_pass_region, "log_plan"),
        patch.object(two_pass.wow_correct, "apply", return_value=corrected),
        patch.object(two_pass, "_tape_scan", side_effect=_tape_scan),
        patch.object(two_pass, "render_incumbent", side_effect=_incumbent),
        patch.object(two_pass.two_pass_switch, "render_alternates", return_value=[]),
        patch.object(two_pass.mains_vote, "tape_family", _family),
        patch.object(two_pass, "_early_groups", return_value=None),
        patch.object(two_pass, "_pass_two", return_value=(corrected, "shift")),
        patch.object(two_pass, "_mux"),
        patch.object(two_pass, "log_msg"),
    ):
        assert two_pass.run("cathar", tmp_path, source, tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is True
    assert seen == {"family": expected, "scan": expected, "incumbent": expected}
    assert corrected.exists() is (expected == corrected)
