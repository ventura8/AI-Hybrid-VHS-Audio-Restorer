"""Shared audio, maps and fixtures of the hybrid review's tests (`test_cathar_repair_apl_review*.py`)."""

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg

RATE = 8000


def event(kind, start, end, channel=None):
    return {"type": kind, "start": start, "end": end, "channel": channel, "severity": 0.5, "meta": {}}


def defect_map(*events):
    return {"version": 2, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}


def wav(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def read(path):
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


def audio(seconds=2, seed=3):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, (seconds * RATE, 2)).astype(np.float32)


@pytest.fixture(name="azimuth")
def azimuth_fixture(monkeypatch):
    """cathar's azimuth on at 5 ms: each event widened by 40 samples at 8 kHz, the fade 24 inside them."""
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", True)
    monkeypatch.setattr(cfg, "CATHAR_AZIMUTH_MAX_MS", 5.0)
    return monkeypatch
