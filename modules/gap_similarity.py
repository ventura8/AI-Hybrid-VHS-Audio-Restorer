"""A long gap filled by copying the stretch of the same recording that fits it best (`two_pass_gap_similarity`, off).

An AR model extrapolates a gap from its edges, and past about 80 ms it fades toward its own decaying response: the
event repair keeps LSAR at twice the order there (`event_repair.LONG_ORDER_SCALE`), which reads -24 to -27 dB on a
steady two-partial tone but falls apart on programme that changes inside the gap. The plan's third tier (gaps over
80 ms) follows Perraudin et al. 2018 ("Inpainting of long audio segments with similarity graphs", IEEE/ACM TASLP):
find a stretch of the same recording whose surroundings match the gap's, and copy it in. This is the plain, one-best
form of that idea, in the waveform: no similarity graph, no spectrogram.

1. The template is the `NEIGHBOUR_S` before the gap and the `NEIGHBOUR_S` after it, read from the window the event
   repair hands in (`SIMILARITY_CONTEXT_S` of context either side while this key is on).
2. Every candidate start whose own surroundings and body lie wholly outside the gap's is scored by the normalised
   cross-correlation of its two neighbourhoods against the template's (one FFT correlation per side, energies from
   cumulative sums). A best score under `MIN_SCORE` copies nothing, and the AR fill stays as it was.
3. The best candidate's body is scaled so its neighbourhoods carry the template's energy, and written over the gap,
   crossfaded with the AR fill already there over `FADE_S` at either end, so the edges keep the AR's continuity.

Only the gap's samples change. With the key off nothing here runs, and every output keeps its bytes.
"""

import numpy as np
import scipy.signal

SIMILARITY_CONTEXT_S = 4.0
NEIGHBOUR_S = 0.030
MIN_SCORE = 0.6
FADE_S = 0.005
MAX_GAIN = 4.0
_TINY = 1e-12


def _sliding_energy(window, length):
    """Energy of every `length`-sample run of `window`, indexed by its first sample."""
    cumulative = np.concatenate(([0.0], np.cumsum(window * window)))
    return cumulative[length:] - cumulative[:-length]


def _clear_of(starts, count, neighbour, span):
    """Whether each candidate's run `c - neighbour .. c + count + neighbour` lies wholly outside `span`'s run."""
    low, high = span[0] - neighbour, span[1] + neighbour
    return (starts + count + neighbour <= low) | (starts - neighbour >= high)


def _candidates(total, count, neighbour, gap, exclude=()):
    """Candidate body starts `c`: the run `c - neighbour .. c + count + neighbour` inside the window and clear of the
    gap's own run and of every `exclude` span (another event of the defect map, not yet repaired)."""
    starts = np.arange(neighbour, total - count - neighbour + 1)
    clear = _clear_of(starts, count, neighbour, gap)
    for low, high in exclude:
        clear &= (starts + count + neighbour <= low) | (starts - neighbour >= high)
    return starts[clear]


def scores(window, start, stop, neighbour, exclude=()):
    """`(candidate starts, normalised correlation of each)`; empty when the window cannot hold a template or a
    candidate. A candidate whose run overlaps an `exclude` span, or whose score is not finite, is left out."""
    count = stop - start
    if start < neighbour or stop + neighbour > len(window):
        return np.zeros(0, dtype=int), np.zeros(0)
    starts = _candidates(len(window), count, neighbour, (start, stop), exclude)
    if starts.size == 0:
        return starts, np.zeros(0)
    pre, post = window[slice(start - neighbour, start)], window[slice(stop, stop + neighbour)]
    corr_pre = scipy.signal.correlate(window, pre, mode="valid", method="fft")
    corr_post = scipy.signal.correlate(window, post, mode="valid", method="fft")
    energy = _sliding_energy(window, neighbour)
    dot = corr_pre[starts - neighbour] + corr_post[starts + count]
    norm = np.sqrt((energy[starts - neighbour] + energy[starts + count]) * (pre @ pre + post @ post))
    score = dot / np.maximum(norm, _TINY)
    finite = np.isfinite(score)
    return starts[finite], score[finite]


def _gain(window, start, stop, best, neighbour):
    """The scale that gives the candidate's neighbourhoods the template's energy, at most `MAX_GAIN`."""
    count = stop - start
    target = np.concatenate((window[slice(start - neighbour, start)], window[slice(stop, stop + neighbour)]))
    source = np.concatenate((window[slice(best - neighbour, best)], window[slice(best + count, best + count + neighbour)]))
    return min(MAX_GAIN, float(np.sqrt((target @ target) / max(source @ source, _TINY))))


def crossfade(count, fade):
    """0 at the gap's edges rising to 1 inside: the copy's weight against the AR fill."""
    weight = np.ones(count)
    if fade <= 0:
        return weight
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(fade) + 0.5) / fade)
    weight[:fade] = ramp
    weight[slice(count - fade, count)] = np.minimum(weight[slice(count - fade, count)], ramp[::-1])
    return weight


def _neighbour(rate):
    return max(1, int(round(NEIGHBOUR_S * rate)))


def neighbour_samples(rate):
    """The template's neighbourhood either side of a gap, in samples at `rate`."""
    return _neighbour(rate)


def best_start(window, start, stop, rate, exclude=()):
    """The best candidate's start, or None unless its score is finite and at least `MIN_SCORE`."""
    starts, score = scores(window, start, stop, _neighbour(rate), exclude)
    if score.size == 0:
        return None
    pick = int(np.argmax(score))
    if not np.isfinite(score[pick]) or float(score[pick]) < MIN_SCORE:
        return None
    return int(starts[pick])


def fill(window, start, stop, rate, exclude=()):
    """Copies the best-matching stretch over `window[start:stop]` (in place), crossfaded with what is there; True when a
    candidate scored `MIN_SCORE` or more. Candidates overlapping an `exclude` span are never copied."""
    return copy_from(window, start, stop, rate, best_start(window, start, stop, rate, exclude))


def copy_from(window, start, stop, rate, best, level=None):
    """Copies the stretch at `best` over `window[start:stop]` (in place), crossfaded; False when `best` is None. Its gain
    is read on the neighbourhoods of `level`, `(start, stop, best)` of a wider span holding the gap (a split gap's outer
    span, clear of pending damage), when given; on the gap's own otherwise."""
    if best is None:
        return False
    neighbour = _neighbour(rate)
    count = stop - start
    copy = _gain(window, *(level or (start, stop, best)), neighbour) * window[slice(best, best + count)]
    if not np.all(np.isfinite(copy)):
        return False
    weight = crossfade(count, min(int(round(FADE_S * rate)), count // 2))
    window[start:stop] = weight * copy + (1.0 - weight) * window[start:stop]
    return True
