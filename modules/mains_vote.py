"""The scan's 'confirmed' and 'family' mains votes (`scanner_mains_vote`): the head's notch checked on the whole signal.

The scan's own vote (`filters._head_mains_vote`) reads the first 32768 samples and asks one bin
per candidate to stand 1.8 times over the bins two either side. On the IA hunt (2026-10-12,
cathar 0.8.0 on CPU) it notched 123 of the 203 clips R0 reads as hum-free, and 29 of the 200
hum-free realistic-v2 speech and chord fixtures. Here that notch is kept only where the whole
analysed signal's eight harmonics of its family stand `MIN_EXCESS_DB` over their own
neighbourhood (`spectral_denoise.harmonic_excess_db`, the reading `detect_mains_hz` votes on):
the vote never adds a notch, so the chord beds a whole-signal vote reads as hum (13.4-15.2 dB of
excess on targets that carry none) cannot gain one.

R0 names the IA clips' hum with `measure_hum.hum_excess_db`, the same computation at the same
6 dB (0.002 dB apart at R0's family, median of the 284 hunt and catalog_hum48 sources), so on the
IA sets this gate agrees with R0 by construction and those counts do not test it. The fixture
labels do: it clears 17 of the 29 false fires on hum-free realistic-v2 fixtures (the 12 it keeps
read 6.1-10.7 dB, 8 of them music) and drops 5 of the 71 right-family notches on hum fixtures,
whose injected 50 Hz hum reads 3.9-5.9 dB over the whole 15 s.

'family' (2026-12-04) also corrects the head's family. The head fires on noise (a notch on 51% of
500 white-noise draws, the family the largest chance ratio of four bins) and the line rate it is
constrained to comes from the CRT head search, which fires on hiss: a PAL tape read at 15734 can
never name its 50 Hz hum. Here the head's vote (as shipped) is only the trigger; the family
is the one of 50 and 60 Hz whose eight harmonics stand higher over their neighbourhood in the whole
analysed signal, at least `MIN_EXCESS_DB`, and its fundamental is notched (the pair covers the
second harmonic). The line rate only breaks an exact tie: it is read off hiss, and on the one close
pair of the 299 measured clips (a-e home video, 6.55 / 6.30 dB, read 15734) a 1 dB band would have
let it pick 60 against detect_mains_hz's 50. A head that did not fire keeps no notch, so neither the
chord beds nor the 29 hum clips the head misses gain one (that stays a separate question). Replayed
on the 299 clips of `v151_v2_confirm/MAINS_VOTE_RATES.csv` (`scripts/replay_mains_family.py`): all
135 noise fires dropped, all 15 wrong families corrected, the 18 right ones kept.
"""

from . import spectral_denoise
from .filters import MAINS_CANDIDATES_BY_LINE_RATE, MAINS_FUNDAMENTAL_BY_HARMONIC
from .utils import log_msg

# measure_hum's "carries hum" line and the gate detect_mains_hz holds auto_pure_linear's canceller to.
# R0 names the IA hum tapes by the same reading at this line, so the IA sets cannot place it (163 of
# the 166 head notches there fall on R0's side of it by construction; the three others are where R0's
# family is not the head's). The labelled fixtures put 12 of the 29 false fires over it and 5 of the
# 71 right-family hum notches under it.
MIN_EXCESS_DB = 6.0
# The two families' fundamentals 'family' chooses between, as detect_mains_hz does.
FAMILIES_HZ = (50.0, 60.0)


def confirmed_notch(signal_data, sample_rate, notch):
    """The head's `notch` where the whole signal's harmonics of its family carry hum, else 0.0 (logged).

    100 Hz reads at 50 and 120 at 60, so the line-rate constraint the head applied still holds.
    A signal shorter than the reading's 16384-sample frame reads 0 dB and keeps no notch.
    """
    if notch <= 0:
        return notch
    family = MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch)
    excess_db = spectral_denoise.harmonic_excess_db(signal_data, sample_rate, family)
    if excess_db >= MIN_EXCESS_DB:
        return notch
    log_msg(
        f"    [Auto-Scan] Mains vote: the head's {notch:g} Hz not confirmed "
        f"({excess_db:.2f} dB of harmonic excess at {family:g} Hz, under {MIN_EXCESS_DB:g}); no notch."
    )
    return 0.0


def _line_rate_family(line_rate_hz):
    """The mains fundamental the video line rate implies, 0.0 when it names no standard."""
    return MAINS_CANDIDATES_BY_LINE_RATE.get(line_rate_hz, (0.0,))[0]


def _best_family(excess_by_family, line_rate_hz):
    """The family with the larger excess; on an exact tie the line rate's family when it names one."""
    ranked = sorted(excess_by_family, key=excess_by_family.get, reverse=True)
    tied = excess_by_family[ranked[0]] == excess_by_family[ranked[1]]
    preferred = _line_rate_family(line_rate_hz)
    return preferred if tied and preferred in excess_by_family else ranked[0]


def family_from_excess(excess_by_family, line_rate_hz=0.0):
    """The family `family_notch` notches given its two readings ({50.0: dB, 60.0: dB}), 0.0 under the gate."""
    family = _best_family(excess_by_family, line_rate_hz)
    return family if excess_by_family[family] >= MIN_EXCESS_DB else 0.0


def family_notch(signal_data, sample_rate, head_notch, line_rate_hz=0.0):
    """The fundamental of the family the whole signal's harmonics carry, when the head fired, else 0.0 (logged).

    `head_notch` is the head's vote; it only triggers the reading.
    """
    if head_notch <= 0:
        return 0.0
    excess = {family: spectral_denoise.harmonic_excess_db(signal_data, sample_rate, family) for family in FAMILIES_HZ}
    family = family_from_excess(excess, line_rate_hz)
    if family <= 0:
        log_msg(
            f"    [Auto-Scan] Mains vote: the head's {head_notch:g} Hz not confirmed "
            f"({excess[50.0]:.2f} / {excess[60.0]:.2f} dB of harmonic excess at 50 / 60 Hz, under {MIN_EXCESS_DB:g}); no notch."
        )
        return 0.0
    if family != MAINS_FUNDAMENTAL_BY_HARMONIC.get(head_notch, head_notch):
        log_msg(
            f"    [Auto-Scan] Mains vote: the head's {head_notch:g} Hz corrected to {family:g} Hz "
            f"({excess[family]:.2f} dB of harmonic excess)."
        )
    return family
