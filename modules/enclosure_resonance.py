"""Camcorder enclosure acoustic resonance detection (1.5-3.5 kHz).

Split out of ``modules.filters`` to keep that module's maintainability index
at or above 20; ``modules.filters`` re-exports the detector and the shape gate.
"""

try:
    import numpy as np
except ImportError:
    np = None

# A resonance is a high-contrast bump of moderate width in the smoothed spectral
# envelope. Measured references: a Q=10..50 resonator reads contrast 26-529 at
# 65-215 Hz wide, a pure tone 23000 at 22 Hz, a voice harmonic 192 at 32 Hz, and
# real speech formants 2.4-16 at 22-580 Hz. Gating on contrast alone would notch
# voice; gating on width alone would notch formants.
RESONANCE_SEGMENT = 4096
RESONANCE_MAX_SEGMENTS = 120
RESONANCE_MIN_WIDTH_HZ = 50.0
RESONANCE_MAX_WIDTH_HZ = 400.0
RESONANCE_MIN_CONTRAST = 20.0


def _averaged_power_spectrum(signal_data, sr):
    """Averages overlapping windowed periodograms into a smooth spectral envelope.

    A single FFT of noise-excited audio fluctuates bin to bin, which hides the
    envelope shape entirely; averaging exposes it.
    """
    seg = RESONANCE_SEGMENT
    if len(signal_data) < seg * 2 or np is None:
        return None, None

    count = min((len(signal_data) - seg) // (seg // 2), RESONANCE_MAX_SEGMENTS)
    starts = np.linspace(0, len(signal_data) - seg, max(count, 1)).astype(int)
    window = np.hanning(seg)
    total = np.zeros(seg // 2 + 1)
    for start in starts:
        end = start + seg
        total += np.abs(np.fft.rfft(signal_data[start:end] * window)) ** 2
    return total / len(starts), np.fft.rfftfreq(seg, 1.0 / sr)


def _envelope_peak_width_hz(band_power, band_freqs, peak_idx):
    """Width in Hz over which the envelope stays above half the peak power."""
    half = float(band_power[peak_idx]) / 2.0
    low = peak_idx
    while low > 0 and band_power[low] > half:
        low -= 1
    high = peak_idx
    while high < len(band_power) - 1 and band_power[high] > half:
        high += 1
    return float(band_freqs[high] - band_freqs[low])


def _is_resonance_shaped(contrast, width_hz):
    """Separates a housing resonance from a formant hump or a harmonic spike."""
    if contrast < RESONANCE_MIN_CONTRAST:
        return False
    return RESONANCE_MIN_WIDTH_HZ <= width_hz <= RESONANCE_MAX_WIDTH_HZ


def _detect_enclosure_resonance_notch(signal_data, sr):
    """Detects a sharp acoustic housing resonance between 1.5 kHz and 3.5 kHz.

    Speech formants peak in this same band, so the loudest bin is not evidence of
    a resonance: across a real 21-tape library every single tape produced one, and
    notching it carves ~167 Hz out of the intelligibility region.

    Args:
        signal_data (numpy.ndarray): Mono audio waveform samples.
        sr (int): Sampling rate in Hz.

    Returns:
        float: Resonance center frequency in Hz (0.0 if not detected).
    """
    power, freqs = _averaged_power_spectrum(signal_data, sr)
    if power is None:
        return 0.0

    mask = (freqs >= 1500.0) & (freqs <= 3500.0)
    band, band_freqs = power[mask], freqs[mask]
    if len(band) == 0:
        return 0.0

    peak_idx = int(np.argmax(band))
    contrast = float(band[peak_idx]) / (float(np.median(band)) + 1e-12)
    if not _is_resonance_shaped(contrast, _envelope_peak_width_hz(band, band_freqs, peak_idx)):
        return 0.0
    return round(float(band_freqs[peak_idx]), 1)
