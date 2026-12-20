"""The control-curve table's grammar (`two_pass_control_table`), apart from `modules/control_curves.py`.

`modules/config.py` validates the key with `parse_table` at import, so this module imports nothing of the app:
one line, cells `route.audibility knob=offset ...` joined by `;`. A cell or knob given twice, an unknown cell or
knob, or an offset that is not a plain finite decimal number (an optional sign, digits with an optional fraction
or a bare fraction such as `.5`, and an optional exponent; no `nan`, `inf`, `0x` or `1_0`) is a ValueError.
"""

import logging
import math
import re

import numpy as np

# The routes of `vhs_analysis.ROUTES` (a test keeps the two equal; that module imports the app's config).
ROUTES = ("silence", "speech", "mixed", "music")
KNOBS = ("noise_bias", "gain_floor_db", "fill_db")
AUDIBILITY_CLASSES = ("inaudible", "faint", "audible", "loud")
# The offsets a cell may hold.
BOUNDS = {"noise_bias": (-1.0, 3.0), "gain_floor_db": (-10.0, 6.0), "fill_db": (-12.0, 12.0)}
CELLS = tuple((route, level) for route in ROUTES for level in AUDIBILITY_CLASSES)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_LOG = logging.getLogger(__name__)


def calculation_stamp(table):
    """Extra cache input for nonzero tables. Bump when the same offsets can produce different frame values.

    Revision 2 counts FFT bins, excludes digital mutes and holds the last played row on padded frames.
    """
    return [("calculation", 2)] if any(any(entry.values()) for entry in table.values()) else []


def default_table():
    """The shipped table: every (route, audibility) cell at offset 0 on every knob."""
    return {cell: {knob: 0.0 for knob in KNOBS} for cell in CELLS}


def bounded(table):
    """`table` with every offset clipped to `BOUNDS` and missing knobs at 0."""
    return {cell: {knob: float(np.clip(entry.get(knob, 0.0), *BOUNDS[knob])) for knob in KNOBS} for cell, entry in table.items()}


def _offset(text, value):
    """A plain finite decimal number from `value`; ValueError naming the cell text on anything else."""
    number = float(value) if _NUMBER.fullmatch(value) else math.nan
    if not math.isfinite(number):
        raise ValueError(f"offset {value!r} is not a finite decimal number in {text!r}")
    return number


def _pairs(text, pairs):
    """`{knob: offset}` from `knob=offset` pairs; ValueError on an unknown or repeated knob."""
    entry = {}
    for pair in pairs:
        knob, sep, value = pair.partition("=")
        if not sep or knob not in KNOBS or knob in entry:
            raise ValueError(f"unknown, malformed or repeated knob {knob!r} in {text!r}")
        entry[knob] = _offset(text, value)
    return entry


def _parse_cell(text):
    """`((route, level), {knob: offset})` from `route.level knob=offset ...`; ValueError on anything else."""
    name, *pairs = text.split()
    cell = tuple(name.split("."))
    if cell not in CELLS:
        raise ValueError(f"unknown cell {name!r} in {text!r}")
    return cell, _pairs(text, pairs)


def parse_table(text):
    """The table `two_pass_control_table` names, bounded: the cells it lists over the shipped table; empty is the
    shipped table. An offset outside BOUNDS is clipped with a WARNING naming the cell, knob, requested and used value. ValueError on a cell,
    knob or number it cannot read, or a cell given twice.
    """
    table = default_table()
    seen = set()
    for part in filter(None, (piece.strip() for piece in str(text or "").split(";"))):
        cell, entry = _parse_cell(part)
        if cell in seen:
            raise ValueError(f"cell {'.'.join(cell)!r} given twice (again with knobs {sorted(entry)})")
        seen.add(cell)
        table[cell].update(entry)
    used = bounded(table)
    _warn_clipped(table, used)
    return used


def clipped_cells(table, used):
    """`[(cell, knob, requested, used)]` for every offset `bounded` moved, in table order."""
    return [
        (cell, knob, entry[knob], used[cell][knob]) for cell, entry in table.items() for knob in entry if entry[knob] != used[cell][knob]
    ]


def _warn_clipped(table, used):
    """A WARNING per offset clipped to BOUNDS: the table (and `control_curves.digest`) holds the used value."""
    for cell, knob, requested, value in clipped_cells(table, used):
        _LOG.warning(
            "two_pass_control_table: %s.%s %s=%g is outside %s; clipped to %g (the curves and the digest use %g).",
            *cell,
            knob,
            requested,
            BOUNDS[knob],
            value,
            value,
        )


def _cell_text(cell, entry):
    """`route.level knob=offset ...` for a cell's non-zero offsets, '' when it has none."""
    moved = " ".join(f"{knob}={entry[knob]:g}" for knob in KNOBS if entry[knob])
    return f"{cell[0]}.{cell[1]} {moved}" if moved else ""


def encode_table(table):
    """The table as `two_pass_control_table`'s one line, cells in table order; '' when every offset is 0.
    Offsets are written with `:g` (6 significant digits), so `parse_table(encode_table(t))` gives back `bounded(t)`
    for a full table only when every offset has 6 or fewer significant digits; others come back rounded."""
    cells = bounded(table)
    texts = (_cell_text(cell, cells[cell]) for cell in CELLS if cell in cells)
    return "; ".join(text for text in texts if text)


def validated(raw_value):
    """`two_pass_control_table` as config.yaml gives it, or '' (the shipped table) with a WARNING when it does not
    parse, so a malformed table never raises at import."""
    text = str(raw_value or "")
    try:
        parse_table(text)
    except ValueError as exc:
        _LOG.warning("Invalid two_pass_control_table=%r (%s); falling back to the shipped table.", text, exc)
        print(f"[Warning] Invalid two_pass_control_table={text!r} ({exc}); falling back to the shipped table.")
        return ""
    return text
