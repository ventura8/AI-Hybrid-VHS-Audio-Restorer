"""One mapped event's audible excess on a mono signal (`modules/ear/defect_residual.py`).

Verified repair reads this after each attempt. The gate's pair reading stays in
`defect_residual`; this module is the single-signal form of the same models.
"""

import numpy as np

from modules import defect_levels
from modules.ear import defect_clip, hum_line

POWER_FLOOR = 1e-20


def event_excess(signal, event, rate, offset_db):
    """The audible excess of one mapped `event` on mono `signal`; 0 when the kind is unread."""
    from modules.ear import defect_residual

    readers = {
        "click": lambda: defect_residual._click_nmr(signal, event, rate, offset_db),
        "crackle": lambda: defect_residual._crackle_excess(signal, event, rate, offset_db),
        "dropout": lambda: _dropout_excess(signal, event, rate),
        "hum": lambda: _hum_excess(signal, event, rate),
        "clip": lambda: defect_clip.clip_excess(signal, event, rate, offset_db),
    }
    reader = readers.get(event.get("type"))
    return max(0.0, float(reader())) if reader is not None else 0.0


def _dropout_excess(signal, event, rate):
    """The dropout depth over `DROPOUT_DEPTH_DB` on `signal`."""
    from modules.ear import defect_residual

    reference = defect_residual._neighbour_power(signal, event, rate)
    start, stop = event["start"], event["end"]
    depth = defect_residual._depth_db(reference, defect_residual._mean_power(signal[start:stop]))
    return max(0.0, depth - defect_levels.DROPOUT_DEPTH_DB)


def _hum_excess(signal, event, rate):
    """The hum-line excess of `signal` on `event`'s span."""
    span = slice(event["start"], event["end"])
    piece = np.asarray(signal[span])
    excess = hum_line.hum_entries(piece, piece, rate)["dsp.hum_line_excess_db"]
    from modules.ear import defect_residual

    return defect_residual._numeric(excess["output"])
