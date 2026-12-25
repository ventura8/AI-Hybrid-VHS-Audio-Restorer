"""The whole tape's side of the judge's hiss context (`two_pass_gate_tape_context`).

`judge` reads a group of scenes on a file of its own. Read from that file alone, the hiss anchor, the programme
band and the loud level are the group's: on tape 004's group 6 (118 s) the anchor did not validate, no hiss reading
was read, and a render that left 11.4 dB of audible hiss under the speech won. The harness reads the same samples
inside the whole tape, where they validate. A `TapeSide` carries that whole-tape context into the group's judge: the
source's profile, anchor and loud level, read once per run on the tape the groups were cut from, and the loud level
of the whole output the judged span ships in (one listener sets one volume for a tape).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modules.ear import hiss_floor, judge_memo


@dataclass(frozen=True)
class TapeSource:
    """The whole source's capture profile, hiss anchor, loud level (dBFS, its mean removed) and R1 mute floor."""

    rate: int
    profile: dict
    anchor: object
    loud_db: float
    digest: str
    mute_floor_db: float | None = None


@dataclass(frozen=True)
class TapeSide:
    """The whole tape one judged span stands on: its source, and the whole output's loud level at the span file's own gain."""

    source: TapeSource
    out_loud_db: float

    @property
    def key(self):
        """What the verdict memo tells two contexts apart by."""
        return self.source.digest, self.out_loud_db, self.source.profile.get("prog_bandwidth_hz"), self.source.mute_floor_db


def memo_key(tape):
    """`tape`'s part of a verdict's memo key: empty for a file judged on its own."""
    return () if tape is None else (tape.key,)


def context(tape, rate, gain_db):
    """The `HissContext` of a span on `tape` read at `rate`, its output matched to the source by `gain_db`; None
    without a tape, or with one at another rate (its anchor's bands would not be the span's)."""
    if tape is None or tape.source.rate != rate:
        return None
    source = tape.source
    spl_db = hiss_floor.L_CRIT_DB - source.loud_db
    return hiss_floor.HissContext(source.anchor, source.profile.get("brickwall_hz"), spl_db, source.loud_db, tape.out_loud_db + gain_db)


def balance_context(tape, rate):
    """`(prog_bandwidth_hz, mute_floor_db)` of `tape` read at `rate`; None without a tape or at another rate."""
    if tape is None or tape.source.rate != rate:
        return None
    return tape.source.profile.get("prog_bandwidth_hz"), tape.source.mute_floor_db


def side(source_wav, output_wav, gain_db=0.0):
    """The `TapeSide` of a span of `source_wav`'s tape whose whole output is `output_wav`; `gain_db` brings the whole
    output to the span file's own level (0 for a span cut from it)."""
    return TapeSide(source(source_wav), loud_db(output_wav) + gain_db)


def source(path):
    """The `TapeSource` of `path`, read once per run."""
    return judge_memo.source_side(("tape", _stamp(path), hiss_floor.L_CRIT_DB), lambda: _on_scratch(path, _source_of))


def loud_db(path):
    """The loud level of the whole of `path` (its mono mix less its mean), read once per run."""
    return judge_memo.source_side(("tape-loud", _stamp(path)), lambda: _on_scratch(path, lambda mono, _rate: hiss_floor.loud_db(mono)))


def _stamp(path):
    info = Path(path).stat()
    return str(path), info.st_mtime_ns, info.st_size


def _on_scratch(path, read):
    """`read(mono, rate)` on the whole file's centred mono mix, held on disk as the judge holds its signals."""
    from modules.ear import judge

    return judge.with_scratch(path, lambda scratch: read(*_centred(path, scratch.allocate)))


def _centred(path, allocate):
    from modules.ear import judge

    mono, rate = judge._mono(path, allocate)
    mono -= np.float32(np.mean(mono, dtype=np.float64)) if len(mono) else 0.0
    return mono, rate


def _source_of(mono, rate):
    from modules.ear import judge, mute_guard

    profile, anchor, loud = judge._source_side(mono, rate)
    floor = mute_guard.source_mute_floor_db(mono, rate, judge.WINDOW_S, judge.HOP_S)
    return TapeSource(rate, profile, anchor, loud, judge_memo.digest(mono), floor)
