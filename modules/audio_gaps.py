"""Timestamp gaps in a source's audio stream, filled with silence on the source's own timeline.

A plain `ffmpeg -i src -acodec pcm_f32le` joins the decoded packets end to end, so a stream
whose packet timestamps jump loses the jumps: gutsy-subs (v1.5.1 holdout) carries five gaps
of about 3 s in its AAC audio, its extraction came out 136.0 s against the source's 150.98 s,
and everything after 10 s played early, up to 15 s by the end, which no constant sync offset
can catch. When the probe finds a gap, the extraction adds `aresample=async=1:min_hard_comp=0.1`,
which inserts silence where the timestamps jump (and keeps the first sample where it is; the
mux places the track at the source's audio start, `modules/mux_format.py`). A gap-free source
gets no filter, so its extraction stays sample-identical to the plain command.
"""

import subprocess

from .utils import FFPROBE_BIN

GAP_MIN_S = 0.1
GAP_FILL_FILTER = f"aresample=async=1:min_hard_comp={GAP_MIN_S}"
PROBE_TIMEOUT_S = 600


def _packets(video_path):
    """(time base, [(pts, duration), ...]) of the first audio stream's packets, in time-base units."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=time_base:packet=pts,duration",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_S, check=False)
    return _parse(out.stdout.decode("utf-8", "replace"))


def _parse(text):
    """Splits ffprobe's csv into the stream's time base and its packets' (pts, duration)."""
    rows = [line.split(",") for line in text.split()]
    return _time_base(rows), sorted(filter(None, map(_packet, rows)))


def _time_base(rows):
    """The stream's time base in seconds from its one-field row ('1/1000'), or None."""
    bases = [row[0] for row in rows if len(row) == 1 and "/" in row[0]]
    return _fraction(bases[-1]) if bases else None


def _fraction(text):
    """'1/1000' as 0.001."""
    num, den = text.split("/")
    return int(num) / int(den)


def _packet(row):
    """(pts, duration) from a packet row, or None when either is missing (N/A)."""
    if len(row) < 2 or not (row[0].lstrip("-").isdigit() and row[1].isdigit()):
        return None
    return int(row[0]), int(row[1])


def find_gaps(base, packets):
    """[(start_s, end_s), ...] where a packet starts more than GAP_MIN_S after the previous one ended."""
    if not base:
        return []
    gaps = []
    for (pts, dur), (nxt, _) in zip(packets, packets[1:]):
        end = pts + dur
        if (nxt - end) * base > GAP_MIN_S:
            gaps.append((end * base, nxt * base))
    return gaps


def gap_filter_args(video_path):
    """['-af', GAP_FILL_FILTER] when the source's audio timestamps jump, else [] (today's extraction)."""
    try:
        gaps = find_gaps(*_packets(video_path))
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return ["-af", GAP_FILL_FILTER] if gaps else []
