"""Timestamp gaps in a source's audio stream, filled with silence on the source's own timeline.

A plain `ffmpeg -i src -acodec pcm_f32le` joins the decoded packets end to end, so a stream
whose packet timestamps jump loses the jumps: gutsy-subs (v1.5.1 holdout) carries five gaps
of about 3 s in its AAC audio, its extraction came out 136.0 s against the source's 150.98 s,
and everything after 10 s played early, up to 15 s by the end, which no constant sync offset
can catch. When the probe finds a gap, the extraction adds `aresample=async=1:min_hard_comp=0.1`.
That filter inserts silence where the timestamps jump by more than 0.1 s, and, because
`async=1` also sets `min_comp` to 0.001, it soft-stretches (resamples) the audio to absorb
every smaller deviation over 1 ms as well; the first sample stays where it is (the mux places
the track at the source's audio start, `modules/mux_format.py`). `audio_gap_fill_hard_only`
(off) adds `min_comp=HARD_ONLY_MIN_COMP_S`, so only the hard fill acts. A gap-free source gets
no filter, so its extraction stays sample-identical to the plain command.

The probe reads the stream the extraction decodes: the restoration passes no `-map`, so ffmpeg
takes its automatic pick (`default_audio_stream`); the ear's cache maps `a:0` and says so.
"""

import hashlib
import subprocess

from . import memory_guard, process_start
from .config import CONFIG
from .utils import FFPROBE_BIN, log_msg

GAP_MIN_S = 0.1
GAP_FILL_FILTER = f"aresample=async=1:min_hard_comp={GAP_MIN_S}"
# swr_next_pts tests min_comp first. Both strict thresholds must admit the same timestamp jumps.
HARD_ONLY_MIN_COMP_S = GAP_MIN_S
HARD_ONLY_FILTER = f"{GAP_FILL_FILTER}:min_comp={HARD_ONLY_MIN_COMP_S}"
PROBE_TIMEOUT_S = 600
# ffmpeg's automatic audio pick (fftools map_auto_audio): the most channels, a default-flagged
# stream ahead by this bonus, the first on a tie; a stream whose channel count reads N/A counts 0
# channels there, never dropped. Not modelled: map_auto_audio also adds 100000000 to a stream that
# delivered packets while avformat_find_stream_info probed (AVSTREAM_EVENT_FLAG_NEW_PACKETS), which
# ffprobe does not print. A file whose higher-scoring audio stream sends no packet in the probe
# window can therefore be read on another stream than ffmpeg decodes.
DEFAULT_DISPOSITION_BONUS = 5000000


def hard_only():
    """`audio_gap_fill_hard_only` (off): fill gaps without the soft stretch under 0.1 s."""
    return bool(CONFIG.get("audio_gap_fill_hard_only", False))


def fill_filter():
    """The extraction's gap filter at the configured setting."""
    return HARD_ONLY_FILTER if hard_only() else GAP_FILL_FILTER


def _warn(message):
    log_msg(f"  [WARNING] Audio gap probe {message}; extracting without gap fill.", level="WARNING")


def _probe_once(cmd, done):
    """One ffprobe run, its CompletedProcess kept in `done`; returns its exit status (`process_start.retrying`)."""
    done.append(subprocess.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_S, check=False))
    return done[-1].returncode


def _failure_cause(out):
    """Why a probe that exited non-zero failed: a start failure (0xC0000142) that outlasted the retries, or its exit
    status and the last line ffprobe wrote to stderr."""
    if process_start.is_start_failure_code(out.returncode):
        return f"could not start (0x{out.returncode & 0xFFFFFFFF:08X}, commit exhausted) after {process_start.RETRIES} retries"
    lines = (out.stderr or b"").decode("utf-8", "replace").strip().splitlines()
    return f"exited {out.returncode}" + (f" ({lines[-1]})" if lines else "")


def _check_probe_failure(cmd, out):
    """Preserve startup diagnostics and check captured errors even when ffprobe started successfully."""
    failure = subprocess.CalledProcessError(out.returncode, cmd, out.stdout, out.stderr)
    if process_start.is_start_failure_code(out.returncode):
        error = RuntimeError(f"Audio gap probe {_failure_cause(out)}; failing the file rather than skip its gap fill.")
        error.__cause__ = failure
        memory_guard.reraise_unrecoverable(error)
    memory_guard.reraise_unrecoverable(failure)


def _run_probe(cmd):
    """ffprobe's stdout, or None with a WARNING naming the cause (a timeout, an error, an exit status); a transient
    start failure (0xC0000142, WinError 1455) is retried first (`process_start.retrying`) and fails the file when it
    outlasts the retries (`memory_guard.reraise_unrecoverable`)."""
    done = []
    try:
        process_start.retrying(lambda: _probe_once(cmd, done), "Audio gap probe", log=log_msg)
    except subprocess.TimeoutExpired as exc:
        memory_guard.reraise_unrecoverable(exc)
        _warn(f"timed out after {PROBE_TIMEOUT_S:g} s")
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        _warn(f"failed ({type(exc).__name__}: {exc})")
        return None
    if done[-1].returncode != 0:
        _check_probe_failure(cmd, done[-1])
        _warn(_failure_cause(done[-1]))
        return None
    return memory_guard.checked_stdout(done[-1]).decode("utf-8", "replace")


def _stream_score(row):
    """(ffmpeg's automatic-pick score, -index, index) of an ffprobe 'index,channels,default' row, or None."""
    index, channels, default = ([_count(field) for field in row.split(",")] + [None] * 3)[:3]
    if index is None or default is None:
        return None
    return (channels or 0) + DEFAULT_DISPOSITION_BONUS * bool(default), -index, index


def _count(field):
    """A non-negative integer field, or None when it reads otherwise (N/A)."""
    field = field.strip()
    return int(field) if field.isdigit() else None


def default_audio_stream(video_path):
    """The absolute index of the audio stream ffmpeg decodes without `-map`, or None when unreadable."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index,channels:stream_disposition=default",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    text = _run_probe(cmd)
    scores = [score for score in map(_stream_score, (text or "").split()) if score]
    return max(scores)[2] if scores else None


def _packets(video_path, stream):
    """(time base, [(pts, duration), ...]) of `stream`'s packets in time-base units, or (None, []) on failure."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        str(stream),
        "-show_entries",
        "stream=time_base:packet=pts,duration",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    text = _run_probe(cmd)
    return (None, []) if text is None else _parse(text)


def _parse(text):
    """Splits ffprobe's csv into the stream's time base and its packets' (pts, duration), in stream order."""
    rows = [line.split(",") for line in text.split()]
    return _time_base(rows), list(filter(None, map(_packet, rows)))


def _time_base(rows):
    """The stream's time base in seconds from its one-field row ('1/1000'), or None."""
    bases = [row[0] for row in rows if len(row) == 1 and "/" in row[0]]
    return _fraction(bases[-1]) if bases else None


def _fraction(text):
    """'1/1000' as 0.001."""
    num, den = text.split("/")
    return int(num) / int(den)


def _packet(row):
    """(pts, duration) from a packet row; None without a pts, duration None when it is missing (N/A)."""
    if len(row) < 2 or not row[0].lstrip("-").isdigit():
        return None
    return int(row[0]), (int(row[1]) if row[1].isdigit() else None)


def _starts_run(previous, packet):
    """Whether `packet` steps back past `previous`'s start (a pts reset or discontinuity)."""
    return packet[0] < previous[0] - (previous[1] or 0)


def _runs(packets):
    """The packets split where the pts steps back past the previous packet's start, each run sorted by pts."""
    cuts = [0] + [i for i in range(1, len(packets)) if _starts_run(packets[i - 1], packets[i])] + [len(packets)]
    return [sorted(packets[start:end], key=lambda packet: packet[0]) for start, end in zip(cuts, cuts[1:]) if end > start]


def _run_gaps(base, run):
    """The gaps inside one monotonic run of packets; a packet without a duration ends nowhere, so opens no gap."""
    gaps = []
    for (pts, dur), (nxt, _) in zip(run, run[1:]):
        end = pts + (dur if dur is not None else nxt - pts)
        if (nxt - end) * base > GAP_MIN_S:
            gaps.append((end * base, nxt * base))
    return gaps


def find_gaps(base, packets):
    """[(start_s, end_s), ...] where a packet starts more than GAP_MIN_S after the previous one ended.

    Packets come in stream order and split into runs wherever the pts steps back by more than a
    packet (a reset or discontinuity; reordering within a packet is sorted out), so a reset is
    never read as a gap spanning two runs. A packet without a pts is skipped; one without a duration
    is taken to reach the next packet.
    """
    if not base:
        return []
    return [gap for run in _runs(packets) for gap in _run_gaps(base, run)]


def probe_gaps(video_path, stream=None):
    """True or False when the stream's audio timestamps were read (they jump by more than GAP_MIN_S, or not); None
    when the probe failed (a timeout, a launch failure, a non-zero exit, unparsable output or no time base), with a
    WARNING, so a cache can tell "no gaps" from "unreadable" and keep only the former.

    `stream` is the ffprobe stream specifier the caller's extraction decodes; None means
    ffmpeg's automatic pick, the stream an extraction without `-map` decodes.
    """
    try:
        if stream is None:
            index = default_audio_stream(video_path)
            stream = "a:0" if index is None else str(index)
        base, packets = _packets(video_path, stream)
        return None if base is None else bool(find_gaps(base, packets))
    except ValueError as exc:
        _warn(f"unreadable ({exc})")
        return None


def has_gaps(video_path, stream=None):
    """Whether the stream's audio timestamps jump by more than GAP_MIN_S (False when unreadable, see `probe_gaps`)."""
    return bool(probe_gaps(video_path, stream))


def filter_args_for(gapped):
    """['-af', fill filter] for a gapped stream, else [] (today's extraction)."""
    return ["-af", fill_filter()] if gapped else []


def gap_filter_args(video_path, stream=None):
    """['-af', fill filter] when the stream's audio timestamps jump, else [] (see `has_gaps`)."""
    return filter_args_for(has_gaps(video_path, stream))


def params_tag():
    """A short hash of every gap-fill parameter, so a cache keyed on it drops stale entries on any change."""
    text = f"{GAP_MIN_S}|{HARD_ONLY_MIN_COMP_S}|{GAP_FILL_FILTER}|{HARD_ONLY_FILTER}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
