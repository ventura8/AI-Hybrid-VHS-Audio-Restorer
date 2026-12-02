"""Synthetic tapes for the pump detector: hiss under gated speech through a 2:1 compander or an AGC, and clean hiss
under reverb tails and sung notes' decays."""

import numpy as np
import scipy.signal

RATE = 44100
HISS = 0.003


def gates_of(rng, seconds):
    """`[(start, stop)]` samples of 0.3-0.8 s bursts with 0.6-1.2 s pauses."""
    gates, at = [], int(0.5 * RATE)
    while at < (seconds - 1.5) * RATE:
        length = int(rng.uniform(0.3, 0.8) * RATE)
        gates.append((at, at + length))
        at += length + int(rng.uniform(0.6, 1.2) * RATE)
    return gates


def _voice(rng, t, top_hz, low_hz=120.0, high_hz=180.0):
    """A harmonic voice on a random fundamental, its harmonics falling 1/k up to `top_hz`."""
    f0 = rng.uniform(low_hz, high_hz)
    return sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0.0, 6.3)) / k for k in range(1, int(top_hz / f0)))


def speech(rng, seconds, gates):
    """Speech-like bursts: a 120-180 Hz harmonic voice to 4 kHz, gated with 5 ms edges."""
    t = np.arange(int(seconds * RATE)) / RATE
    out = np.zeros(len(t))
    for lo, hi in gates:
        ramp = np.arange(hi - lo)
        edge = np.minimum(1.0, np.minimum(ramp, ramp[::-1]) / (0.005 * RATE))
        out[lo:hi] = 0.1 * _voice(rng, t[lo:hi], 4000.0) * edge
    return out


def follower(level, attack_s, release_s):
    """A peak detector with the given attack and recovery time constants."""
    up, down = np.exp(-1.0 / (attack_s * RATE)), np.exp(-1.0 / (release_s * RATE))
    out, state = np.empty(len(level)), float(level[0])
    for i, value in enumerate(level):
        coeff = up if value > state else down
        state = coeff * state + (1.0 - coeff) * value
        out[i] = state
    return out


def compander(seed, seconds=12.0, attack_s=0.005, release_s=0.07, depth=1.0):
    """Gated speech through a mistracking 2:1 compander: the hiss rides the decoder's gain, half the programme's peak
    level in dB over the hiss, followed with `attack_s` and `release_s` and scaled by `depth`. Returns the audio and the gates."""
    rng = np.random.default_rng(seed)
    gates = gates_of(rng, seconds)
    voice = speech(rng, seconds, gates)
    level = 20.0 * np.log10(np.abs(voice) + HISS)
    gain_db = depth * 0.5 * (follower(level, attack_s, release_s) - 20.0 * np.log10(HISS))
    return (voice + rng.normal(0.0, HISS, len(voice)) * 10.0 ** (gain_db / 20.0))[:, None], gates


def agc(seed, seconds=12.0):
    """Gated speech whose hiss an AGC pulls 8 dB down under each burst, recovering over 0.4 s."""
    rng = np.random.default_rng(seed)
    gates = gates_of(rng, seconds)
    voice = speech(rng, seconds, gates)
    loud = np.zeros(len(voice))
    for lo, hi in gates:
        loud[lo:hi] = 1.0
    gain_db = -8.0 * follower(loud, 0.005, 0.4)
    return (voice + rng.normal(0.0, HISS, len(voice)) * 10.0 ** (gain_db / 20.0))[:, None], gates


def _bursts(rng, length, gates):
    """Pink-ish noise bursts to 8 kHz on the gates."""
    b, a = scipy.signal.butter(1, 1000.0 / (RATE / 2))
    pink = scipy.signal.lfilter(b, a, rng.normal(0.0, 0.3, length))
    mask = np.zeros(length, dtype=bool)
    for lo, hi in gates:
        mask[lo:hi] = True
    return np.where(mask, pink, 0.0)


def reverb(seed, seconds=12.0, rt60=1.2, bright=False):
    """Gated speech (or, `bright`, noise bursts to 8 kHz) through a 1.2 s noise reverb, over steady hiss."""
    rng = np.random.default_rng(seed)
    gates = gates_of(rng, seconds)
    dry = _bursts(rng, int(seconds * RATE), gates) if bright else speech(rng, seconds, gates)
    size = int(rt60 * RATE)
    tail = rng.normal(0.0, 1.0, size) * np.exp(-6.9 * np.arange(size) / size)
    wet = scipy.signal.fftconvolve(dry, tail / np.sqrt(np.sum(tail**2)))[: len(dry)]
    return (dry + wet + rng.normal(0.0, HISS, len(dry)))[:, None], gates


def sung(seed, seconds=12.0, decay_s=0.6):
    """Sung notes (harmonic tones to 6 kHz) ending on a `decay_s` exponential tail, over steady hiss."""
    rng = np.random.default_rng(seed)
    gates = gates_of(rng, seconds)
    t = np.arange(int(seconds * RATE)) / RATE
    out = rng.normal(0.0, HISS, len(t))
    for lo, hi in gates:
        end = min(len(t), hi + int(4 * decay_s * RATE))
        env = np.concatenate([np.ones(hi - lo), np.exp(-np.arange(end - hi) / (decay_s * RATE))])
        out[lo:end] += 0.1 * env * _voice(rng, t[lo:end], 6000.0, 200.0, 400.0)
    return out[:, None], gates
