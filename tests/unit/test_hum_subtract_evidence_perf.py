"""`TapeEvidence` under a pool (modules/hum_subtract.py): a lock per span, the rate read once, picklable.

The output must not move: every reading is compared with the span read directly (`_span_evidence`, what the
single-lock form stored), and threaded and unpickled estimates with serial ones.
"""

import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000
SPAN_S = 6.0
COUNT = 8


def _tape(tmp_path):
    length = int(SPAN_S * RATE)
    clock = np.arange(COUNT * length) / RATE
    hum = sum(0.003 * np.sin(2 * np.pi * 50.0 * k * clock + 0.3 * k) for k in (1, 2, 3))
    gate = (np.arange(COUNT * length) // length) % 2 == 0
    noise = 0.003 * np.random.default_rng(4).standard_normal((COUNT * length, 2))
    path = tmp_path / "tape.wav"
    sf.write(path, noise + np.stack([hum * gate, hum * ~gate], axis=1), RATE, subtype="FLOAT")
    found = [defect_span_apply.Span(k * length, (k + 1) * length, (0, 1), meta={"mains_hz": 50.0}) for k in range(COUNT)]
    return path, found


def _all_near(evidence, found):
    return [evidence.near(span, channel) for span in found for channel in (0, 1)]


def test_threaded_readings_match_the_direct_reads(tmp_path):
    path, found = _tape(tmp_path)
    with sf.SoundFile(str(path)) as source:
        direct = [hum_subtract._span_evidence(source, span, None) for span in found]
    evidence = hum_subtract.file_evidence(path, found, None)
    with ThreadPoolExecutor(max_workers=6) as pool:
        threaded = list(pool.map(evidence.readings, found * 3))
    assert threaded == direct * 3
    assert any(direct)


def test_threaded_estimates_match_serial_ones(tmp_path):
    path, found = _tape(tmp_path)
    serial = _all_near(hum_subtract.file_evidence(path, found, None), found)
    evidence = hum_subtract.file_evidence(path, found, None)
    jobs = [(span, channel) for span in found for channel in (0, 1)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        threaded = list(pool.map(lambda job: evidence.near(*job), jobs))
    assert threaded == serial
    assert any(serial)


def test_each_span_is_read_once_under_threads(tmp_path, monkeypatch):
    path, found = _tape(tmp_path)
    reads, guard = [], threading.Lock()
    real = hum_subtract._span_evidence

    def counted(source, span, strategy):
        with guard:
            reads.append(span.start)
        return real(source, span, strategy)

    monkeypatch.setattr(hum_subtract, "_span_evidence", counted)
    evidence = hum_subtract.file_evidence(path, found, None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(evidence.readings, found * 4))
    assert sorted(reads) == sorted(span.start for span in found)


def test_the_rate_is_read_once(tmp_path, monkeypatch):
    path, found = _tape(tmp_path)
    calls = []
    real = hum_subtract.sf.info
    monkeypatch.setattr(hum_subtract.sf, "info", lambda name: calls.append(name) or real(name))
    evidence = hum_subtract.file_evidence(path, found, None)
    _all_near(evidence, found)
    assert len(calls) == 1
    assert evidence.sample_rate() == RATE


def test_the_evidence_pickles_and_estimates_alike(tmp_path):
    path, found = _tape(tmp_path)
    evidence = hum_subtract.file_evidence(path, found, None)
    expected = _all_near(evidence, found)
    loaded = pickle.loads(pickle.dumps(evidence))
    assert loaded.cache == evidence.cache
    assert not loaded.span_locks
    assert _all_near(loaded, found) == expected
    fresh = pickle.loads(pickle.dumps(hum_subtract.file_evidence(path, found, None)))
    assert _all_near(fresh, found) == expected
