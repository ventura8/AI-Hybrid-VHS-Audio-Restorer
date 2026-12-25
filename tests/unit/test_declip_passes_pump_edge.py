"""Review fixes of 2026-12-03: declip's repeat Janssen passes refit on the filled runs, other damage in the solve band
is never known data, and a pump event ends inside the file and needs a frame after its release."""

import numpy as np

from modules import defect_pump, event_repair, event_repair_lsar

RATE = 48000


def _clean(seconds=0.25, seed=3):
    """Three partials and a faint floor."""
    t = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    partials = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 1210 * t) + 0.15 * np.sin(2 * np.pi * 2300 * t)
    return partials + 0.002 * rng.standard_normal(len(t))


def _two_runs(clean):
    """Two clipped runs closer than the AR order, cut into a copy of `clean`; returns the window and the missing indices."""
    window = clean.copy()
    missing = np.concatenate([np.arange(5000, 5012), np.arange(5020, 5030)])
    window[missing] = 0.9
    return window, missing


def test_the_repeat_passes_refit_on_the_filled_runs(monkeypatch):
    """Each pass after the first fits a model on a window holding the filled runs, so the passes change the result."""
    clean = _clean()
    exclude = np.zeros(len(clean), dtype=bool)
    fitted = []
    real = event_repair.impulse_repair._ar_coefficients

    def record(samples, order):
        fitted.append(len(samples))
        return real(samples, order)

    monkeypatch.setattr(event_repair.impulse_repair, "_ar_coefficients", record)
    window, missing = _two_runs(clean)
    assert event_repair.interpolate_runs(window, missing, 16, exclude)
    assert fitted[0] == len(clean) - len(missing)
    assert all(count == len(clean) for count in fitted[1:])
    once = _two_runs(clean)[0]
    monkeypatch.setattr(event_repair_lsar, "JANSSEN_ITERATIONS", 1)
    event_repair.interpolate_runs(once, missing, 16, exclude)
    assert not np.array_equal(once[missing], window[missing])


def test_other_damage_in_the_band_is_solved_not_read():
    """A sample still at another cluster's ceiling inside the band is left as it is and does not move the solve."""
    clean = _clean()
    missing = np.arange(5000, 5010)
    damaged = np.zeros(len(clean), dtype=bool)
    damaged[5014:5018] = True
    coefficients = event_repair._coefficients(clean, 16)
    results = []
    for level in (0.9, -0.9):
        window = clean.copy()
        window[damaged] = level
        assert event_repair_lsar.masked_lsar(window, missing, coefficients, damaged)
        assert np.all(window[damaged] == level)
        results.append(window[missing].copy())
    np.testing.assert_allclose(results[0], results[1], atol=1e-12)


def _route(monkeypatch, damaged):
    """Which solve `_declip_cluster` takes for the lone run 5000-5010 over `damaged`."""
    calls = []
    monkeypatch.setattr(event_repair, "interpolate", lambda *args: calls.append("lone") or True)
    monkeypatch.setattr(event_repair, "interpolate_runs", lambda *args: calls.append("joint") or True)
    assert event_repair._declip_cluster(np.zeros(10000), [(5000, 5010)], damaged, 16)
    return calls


def test_a_lone_run_alone_keeps_the_contiguous_solve(monkeypatch):
    """A one-run cluster with no other damage within the order goes to `interpolate`, as before."""
    damaged = np.zeros(10000, dtype=bool)
    damaged[5000:5010] = True
    assert _route(monkeypatch, damaged) == ["lone"]


def test_a_lone_run_near_other_damage_takes_the_masked_solve(monkeypatch):
    """A one-run cluster with other damage within the order goes to `interpolate_runs`."""
    damaged = np.zeros(10000, dtype=bool)
    damaged[5000:5010] = True
    damaged[5020:5022] = True
    assert _route(monkeypatch, damaged) == ["joint"]


def test_declip_gains_on_clipped_multi_run_signals():
    """On clipped partials the fixed passes bring the clipped samples closer to the truth than one pass does."""
    clean = _clean(seconds=0.1, seed=5)
    level = 0.7 * float(np.max(np.abs(clean)))
    window = np.clip(clean, -level, level)
    clipped = np.abs(clean) >= level
    assert event_repair.declip(window, 1024, len(clean) - 1024, 0.5, RATE)
    inner = clipped.copy()
    inner[:1024] = False
    inner[slice(len(clean) - 1024, None)] = False
    error = np.sum((window[inner] - clean[inner]) ** 2)
    assert 10.0 * np.log10(np.sum(clean[inner] ** 2) / error) > 20.0


def _found():
    return {"band": 0, "spread": 1.0, "slope": 0.5, "lift": 3.0}


def test_a_pump_event_ends_at_the_file_length():
    """The event's end is clamped to the file's last sample; without a length it runs its full recovery."""
    stop = 1000 + int(defect_pump.RECOVERY_S * RATE)
    assert defect_pump._event(1000, _found(), 1, RATE)["end"] == stop
    assert defect_pump._event(1000, _found(), 1, RATE, total=stop - 5)["end"] == stop - 5


def test_a_release_at_the_last_frame_is_no_recovery(monkeypatch):
    """A loud passage whose first quiet frame is the buffer's last yields no release; one with a frame after it does."""
    loud = np.array([False, True, True, False, False, True, True, False])
    monkeypatch.setattr(defect_pump, "programme_db", lambda levels: levels)
    monkeypatch.setattr(defect_pump, "frame_classes", lambda programme: (None, loud))
    monkeypatch.setattr(defect_pump, "loud_runs", lambda flags: [(1, 3), (5, 7)])
    assert defect_pump._releases(None, 100, 0) == [3 * 100 + defect_pump.FFT_SIZE // 2]


def test_pump_events_pass_the_file_length(monkeypatch):
    """`pump_events` clamps each event to `total`."""
    monkeypatch.setattr(defect_pump, "_readable", lambda mono, rate: True)
    monkeypatch.setattr(defect_pump, "band_levels_db", lambda mono, rate: (None, 100))
    monkeypatch.setattr(defect_pump, "reading", lambda levels: _found())
    monkeypatch.setattr(defect_pump, "pumps", lambda found: 1)
    monkeypatch.setattr(defect_pump, "_releases", lambda levels, hop, offset: [900])
    events = defect_pump.pump_events(np.zeros(10), RATE, 0, (0, 1000), total=950)
    assert [event["end"] for event in events] == [950]
