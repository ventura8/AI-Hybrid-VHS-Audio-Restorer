"""How many files a batch restores at once, sized to this machine's hardware and each file's length.

Every job is a child interpreter restoring one file, and its output is the same bytes as a solo
run, so the job count changes only the time a folder takes and the memory it needs. The machine
is read from its totals (physical cores, installed RAM under a container's limit, the GPU's
memory), never from what is free at the moment: a batch started while another restoration runs
read the RTX 5090 at 5.9 GB free one minute and 30 GB the next (2026-11-29).

Per-job costs, measured on 2026-11-29 on seven `auto` jobs restoring 9-29 min tapes (RTX 5090,
61.6 GB of RAM, sampled every 15 s): 3.7 GB of GPU memory each, and a host commit of 7 GB plus
7.2 GB per hour of tape (8.1 GB at 8.9 min, 10.4 GB at 28.5 min). Eight such jobs committed
more than the machine holds: six of eighteen tapes failed and one lost a stage. So:

- the job count (`slots`) comes from the mode's own resource: cathar runs every stage
  single-threaded, one physical core per file; the FFmpeg-only modes two cores per file; the
  neural modes the GPU's memory over `NEURAL_VRAM_GB` (3.7 GB measured, 6 GB budgeted for the
  inference peaks the 15 s samples miss; CUDA ran out at eight jobs), and one job on a machine
  without a GPU, where one job's torch threads already fill the cores;
- each file then starts only while its own RAM need (`file_ram_gb`, from its length) fits in
  the host's budget beside the files already running (`restore_audio_hybrid`), so one 2 h tape
  and three short ones may share a machine that could not hold four long ones.

An integer `batch_jobs` caps the count instead of the cores or the GPU; the RAM admission
still applies, since a count alone cannot know a folder's tape lengths. Past this budget each file
also waits for the system's free memory just before its child starts (`batch_free_memory`); that wait never changes
the count.

Two-pass restoration (`two_pass_enable`, on by default) restores a batch one file at a time
(`two_pass_job_count`): the user, 2026-12-02, "lets hold off Batch parallelism for a future
release. have it disabled for two pass for now." Parallel batches return for two-pass in a
future release, after measurement; with two-pass off the sizing above is unchanged.
"""

import contextlib
import logging
import os

AUTO = "auto"
MAX_JOBS = 16

CPU_SERIAL_MODES = frozenset({"cathar", "cathar_vhs"})
FFMPEG_MODES = frozenset({"vhs_native", "ffmpeg_native", "auto_vhs_native", "auto_ffmpeg_native", "arnndn_speech"})

NEURAL_VRAM_GB = 6.0
FFMPEG_CORES_PER_JOB = 2
# The host commit per job: a base (interpreter, torch, the models' host side) plus the decoded
# tape and its stage copies, which grow with length. Measured on the neural chain; the cathar and
# FFmpeg chains hold the same float copies of the tape in their Python stages, without the models.
NEURAL_BASE_RAM_GB = 7.0
OTHER_BASE_RAM_GB = 3.0
RAM_GB_PER_HOUR = 7.2
# The MDXC (Mel-RoFormer) separator's host RAM per hour of its chunk, for scheduling only (`apl_render_peak_gb`):
# the whole process tree of `auto` on a 65 min tape, denoised by `denoise_mel_band_roformer_aufr33` in two 33 min
# chunks, peaked at 6.37 GB (`D:/ai_restore_work/v151_longtape/mem_auto.csv`, `run_auto.log`, t=139-517 s). Charging
# that whole peak to one 33 min chunk reads 11.6 GB/h; doubled for margin, 23.2, rounded up to 24. The VR (UVR)
# models keep `denoise_chunking.HOST_GB_PER_HOUR` (32), which also still sets the chunk length. Provisional: the
# 6.37 GB is the tree's RSS on CUDA, not its private commit; re-measure one chunk with `tree_private_gb`.
MDXC_HOST_GB_PER_HOUR = 24.0
# cathar's own peak, `declip --method spade` on a stereo tape, in GiB (2**30 bytes, as `total_ram_gb`): the two
# per-channel SPADE processes summed 50.17 GB (46.7 GiB) of RSS, about 25.3 GB each, on a 65.4 min stereo 48 kHz
# tape, every third segment gained x4 into clipping (`D:/ai_restore_work/v151_longtape/mem_cathar.csv`, t=7228 s,
# the summed RSS of the process tree; the declip input `longtape1h.in.wav`): 42.9 GiB per hour. Earlier readings
# were lower bounds or milder tapes: SOTI 3.41 GB (7.2 min, 44.1 kHz, mildly clipped, 28 GB per hour), Gaudeamus 2x
# 11.8 GB (28 min, 25), a 32 min tape 7.9 GB (14.8), and "past 26 GB" only where a run died with Windows error 1455.
# SPADE's work follows the clipped samples, so the steep, measured slope is the model, with a 5 % margin. `auto` may
# route to cathar, so it takes the larger model.
CATHAR_RAM_GB_PER_HOUR = 45.0
AUTO_MODES = frozenset({"auto"})
RAM_MARGIN = 1.15
# A two-pass cathar render on the worker beside the file's own chain (`two_pass_concurrent_cathar`) holds its own
# float copies of the group at cathar's declip slope (`CATHAR_RAM_GB_PER_HOUR`) over its own 1 GB base.
CATHAR_RENDER_BASE_GB = 1.0
CONCURRENT_CATHAR_MODES = frozenset({AUTO, "cathar", "cathar_vhs"})
# cathar's whole-file dehum ahead of APL (`two_pass_cathar_repair_for_apl`, `auto_cathar_repair_for_apl`,
# `modules/cathar_repair_apl.py`): the CLI's peak working set was 83.7 MB on a 60 s stereo 48 kHz float file
# (cathar 0.8.0, `dehum --freq 50 --harmonics 8 --adaptive`, sampled every 20 ms, 2026-12-03), 4.9 GB per hour; 5 GB per
# hour of the group, beside the parent's own copies, only with a key on in the modes whose groups render APL.
DEHUM_RAM_GB_PER_HOUR = 5.0
APL_GROUP_MODES = frozenset({AUTO, "auto_pure_linear"})
# What the batch leaves to the system and other programs: a tenth of the RAM, at least 4 GB,
# and 1.5 GB of the GPU for the desktop.
RAM_RESERVE_SHARE, RAM_RESERVE_MIN_GB = 0.10, 4.0
VRAM_RESERVE_GB = 1.5
# Apple Silicon shares one memory between the GPU and the host: half of it goes to the models.
MPS_GPU_SHARE = 0.5


def parse(raw_value):
    """`auto`, or the integer 1..MAX_JOBS the setting names; anything else is `auto` with a warning."""
    if _means_auto(raw_value):
        return AUTO
    value = _whole_number(raw_value)
    if value == 0:
        return AUTO
    return value if value is not None and 1 <= value <= MAX_JOBS else _rejected(raw_value)


def _means_auto(raw_value):
    return raw_value is None or (isinstance(raw_value, str) and raw_value.strip().lower() in (AUTO, ""))


def _whole_number(raw_value):
    """The integer the value spells exactly (3, 3.0, "3"), or None (True, 3.5, "three")."""
    if isinstance(raw_value, bool):
        return None
    try:
        value = int(raw_value)
        exact = value == float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if exact else None


def _rejected(raw_value):
    print(f"[Warning] Invalid batch_jobs={raw_value!r}; expected 'auto' or 1..{MAX_JOBS}. Using 'auto'.")
    return AUTO


def mode_class(mode):
    """`cpu` for cathar, `ffmpeg` for the FFmpeg-only modes, `neural` for every other mode."""
    if mode in CPU_SERIAL_MODES:
        return "cpu"
    return "ffmpeg" if mode in FFMPEG_MODES else "neural"


def physical_cores():
    """The physical core count, the logical one when psutil cannot tell."""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
    except (ImportError, OSError):
        cores = None
    return max(1, cores or os.cpu_count() or 1)


def total_ram_gb():
    """The installed RAM in GB, capped by a container's limit; None when unknown."""
    from .denoise_chunking import cgroup_memory_gb

    try:
        import psutil

        total = psutil.virtual_memory().total / 2**30
    except (ImportError, OSError):
        return None
    limit = cgroup_memory_gb()
    return total if limit is None else min(total, limit)


def gpu_memory_gb(hardware):
    """The GPU's memory in GB (`modules.hardware` reads the device's total), half of Apple's
    unified memory, or 0 without a GPU."""
    if hardware.IS_MPS:
        return hardware.GPU_VRAM_GB * MPS_GPU_SHARE
    if hardware.CUDA_DEVICE is None or str(hardware.CUDA_DEVICE) == "mps":
        return 0.0
    return float(hardware.GPU_VRAM_GB or 0.0)


def machine():
    """The hardware the batch is sized to."""
    from . import hardware

    return {"cores": physical_cores(), "ram_gb": total_ram_gb(), "vram_gb": gpu_memory_gb(hardware)}


def ram_budget_gb(host):
    """The RAM the batch's jobs may hold together; None when the RAM is unknown (no admission)."""
    total = host["ram_gb"]
    if total is None:
        return None
    return max(total - max(RAM_RESERVE_MIN_GB, total * RAM_RESERVE_SHARE), 1.0)


def presets_enabled():
    """Whether two-pass runs setting presets, the strength search, the model switch or the region choice, each render
    in a child process beside the file's own (`two_pass_presets.run_child`)."""
    from . import config as cfg

    children = cfg.TWO_PASS_CANDIDATES or cfg.TWO_PASS_SEARCH or cfg.TWO_PASS_MODEL_SWITCH or cfg.TWO_PASS_REGION_SELECT
    return bool(cfg.TWO_PASS_ENABLE and children)


def processes_per_file():
    """The restoring processes one file holds at its peak: 2 while a preset child renders beside the parent, else 1."""
    return 2 if presets_enabled() else 1


def file_ram_gb(mode, seconds, longest_s=None):
    """The host memory one file of `seconds` needs in `mode`, with the margin; a preset child's need again when presets
    run (a neural child takes about 7 GB plus 7.2 GB per hour, as the parent does). cathar takes 3 GB plus 45 GB per
    hour (its declip), and `auto`, which may route there, the larger of its two models; two-pass's concurrent cathar
    render adds its own need (`concurrent_render_ram_gb`), and cathar's dehum ahead of APL its own
    (`cathar_repair_ram_gb`). `longest_s` is the chunked declip's longest planned span when known
    (`declip_chunked_need_gb`)."""
    hours = max(seconds or 0.0, 0.0) / 3600
    one = _own_ram_gb(mode, hours, longest_s)
    if mode in AUTO_MODES:
        one = max(one, OTHER_BASE_RAM_GB + cathar_declip_ram_gb(seconds, longest_s))
    child = NEURAL_BASE_RAM_GB + RAM_GB_PER_HOUR * hours if presets_enabled() else 0.0
    need = one + child + concurrent_render_ram_gb(mode, seconds, longest_s) + cathar_repair_ram_gb(mode, seconds)
    return need * RAM_MARGIN


def cathar_repair_ram_gb(mode, seconds):
    """cathar dehum's peak beside an APL group render with cathar's repair ahead of APL on (`DEHUM_RAM_GB_PER_HOUR`
    over the tape's length, a group's upper bound); none with both keys off, two-pass off or a mode without APL groups."""
    if not _cathar_repair_keyed(mode):
        return 0.0
    return DEHUM_RAM_GB_PER_HOUR * max(seconds or 0.0, 0.0) / 3600


def _cathar_repair_keyed(mode):
    """Whether two-pass may run cathar's dehum ahead of APL in `mode`."""
    from . import config as cfg

    keyed = cfg.TWO_PASS_CATHAR_REPAIR_FOR_APL or (mode == AUTO and cfg.AUTO_CATHAR_REPAIR_FOR_APL)
    return bool(mode in APL_GROUP_MODES and cfg.TWO_PASS_ENABLE and keyed)


def concurrent_render_ram_gb(mode, seconds, longest_s=None):
    """The RAM two-pass's concurrent cathar render (`modules/two_pass_concurrency.py`) holds beside the file's own
    chain: a group at most the tape's length at cathar's declip slope, in the modes whose groups render cathar; none
    with the switch off."""
    from . import config as cfg

    if mode not in CONCURRENT_CATHAR_MODES or not (cfg.TWO_PASS_ENABLE and cfg.TWO_PASS_CONCURRENT_CATHAR):
        return 0.0
    return CATHAR_RENDER_BASE_GB + cathar_declip_ram_gb(seconds, longest_s)


def cathar_declip_ram_gb(seconds, longest_s=None):
    """cathar's declip peak on a stereo tape of `seconds` on this machine: 45 GB per hour whole, or the chunked need
    when the render's own rule chunks it (`cathar_declip_split.declip_need_gb`)."""
    seconds = max(seconds or 0.0, 0.0)
    if declips_in_chunks(seconds, 2, total_ram_gb()):
        return declip_chunked_need_gb(seconds, 2, longest_s)
    return CATHAR_RAM_GB_PER_HOUR * seconds / 3600


# A cathar declip process's RAM (`cathar_declip_split`): the cathar slope (`CATHAR_RAM_GB_PER_HOUR`, per hour of
# stereo tape) split over the two channels, plus a small base.
DECLIP_PART_BASE_GB = 0.3
DECLIP_PART_GB_PER_CHANNEL_HOUR = CATHAR_RAM_GB_PER_HOUR / 2.0


def declip_part_need_gb(frames, rate):
    """The RAM one mono declip process of `frames` samples holds, in GB."""
    return DECLIP_PART_BASE_GB + DECLIP_PART_GB_PER_CHANNEL_HOUR * frames / rate / 3600.0


def declip_whole_need_gb(frames, rate, channels):
    """The RAM the whole-file declip of `channels` channels holds in one process, in GB: what `declip_whole_fits` picks
    the path on. The parts that run at once hold `declip_split_need_gb`."""
    return DECLIP_PART_BASE_GB + DECLIP_PART_GB_PER_CHANNEL_HOUR * channels * frames / rate / 3600.0


def declip_split_need_gb(frames, rate, channels):
    """The RAM the whole-file declip holds with every channel in its own process at once, in GB: the same slope as one
    process, and every process's own base. Schedules and reserves only; the path never reads it."""
    return channels * declip_part_need_gb(frames, rate)


def declip_whole_fits(seconds, channels, total_gb):
    """Whether the whole-file declip of `seconds` of `channels` channels ever fits the machine: its need within
    `total_gb` less the system's reserve (`RAM_RESERVE_*`). A function of the tape and the machine's total RAM only,
    never of the RAM free now, so the path, and with it every sample, is the same on every run; True when the RAM is
    unknown."""
    if total_gb is None:
        return True
    budget = total_gb - max(RAM_RESERVE_MIN_GB, total_gb * RAM_RESERVE_SHARE)
    return declip_whole_need_gb(max(seconds or 0.0, 0.0), 1.0, channels) <= budget


def declips_in_chunks(seconds, channels, total_gb):
    """Whether cathar's declip runs in time chunks: `cathar_declip_chunked` on, or the whole file never fits
    (`declip_whole_fits`). The one decision the render (`cathar_declip_split.needs_chunks`) and the RAM models share."""
    from . import config as cfg

    return bool(getattr(cfg, "CATHAR_DECLIP_CHUNKED", False)) or not declip_whole_fits(seconds, channels, total_gb)


def declip_chunked_need_gb(seconds, channels, longest_s=None):
    """The chunked declip's RAM: one mono part per physical core at once (`cathar_declip_split.worker_count`), each of
    the longest planned span, `longest_s` (`cathar_declip_split.longest_span_s`), or, before the cuts are planned, one
    chunk's length (`cathar_declip_chunk_minutes`); `channels` channels' parts in all; never over the need of one
    whole-channel part per channel (`declip_split_need_gb`). A tape
    clipped throughout has few or no safe cuts, so its longest span, and the stage's reservation, may be a whole
    channel: the stage reserves that once planned (`cathar_declip_split.declip_channels`)."""
    seconds = max(seconds or 0.0, 0.0)
    chunk = min(seconds, _span_s(longest_s))
    if chunk <= 0:
        return 0.0
    parts = channels * int(-(-seconds // chunk))
    return min(min(parts, physical_cores()) * declip_part_need_gb(chunk, 1.0), declip_split_need_gb(seconds, 1.0, channels))


def _span_s(longest_s):
    """The planned longest span, or the configured chunk length when the cuts are not planned yet."""
    from . import config as cfg

    if longest_s is not None:
        return max(float(longest_s), 0.0)
    return float(getattr(cfg, "CATHAR_DECLIP_CHUNK_MINUTES", 5.0)) * 60.0


def declip_need_gb(seconds, channels, total_gb, longest_s=None):
    """The declip's peak on this machine: the chunked need when it chunks (`declips_in_chunks`), else every whole
    channel's at once (`declip_split_need_gb`)."""
    if declips_in_chunks(seconds, channels, total_gb):
        return declip_chunked_need_gb(seconds, channels, longest_s)
    return declip_split_need_gb(max(seconds or 0.0, 0.0), 1.0, channels)


def separator_gb_per_hour():
    """The APL separator's host RAM per hour of chunk: `MDXC_HOST_GB_PER_HOUR` only when every model the render can
    resolve is a named MDXC checkpoint, else the VR rate (32). An empty model follows the chain's own VR choice
    (`processing`), and `two_pass_model_switch` may load VR or other models, so either keeps 32."""
    from . import config as cfg
    from . import denoise_chunking, denoise_model

    models = (getattr(cfg, "APL_NEURAL_MODEL", ""), getattr(cfg, "APL_MUSIC_NEURAL_MODEL", ""))
    mdxc = all(map(denoise_model.is_mdxc_checkpoint, models)) and not getattr(cfg, "TWO_PASS_MODEL_SWITCH", False)
    return MDXC_HOST_GB_PER_HOUR if mdxc else denoise_chunking.HOST_GB_PER_HOUR


def apl_render_peak_gb(seconds, total_gb):
    """The APL chain's own peak on a group of `seconds`: the neural base and its float copies (7.2 GB/h), plus the
    separator on one chunk at its model's rate (`separator_gb_per_hour`); the chunk, sized to half of `total_gb` at
    the VR rate (`denoise_chunking`), or the whole group when shorter. Scheduling only: no sample changes."""
    from . import denoise_chunking

    chunk = denoise_chunking.resolved_chunk_seconds(total_gb)
    seconds = max(seconds or 0.0, 0.0)
    neural = separator_gb_per_hour() * min(seconds, chunk) / 3600
    return NEURAL_BASE_RAM_GB + RAM_GB_PER_HOUR * seconds / 3600 + neural


def concurrent_render_fits(cathar_need_gb, apl_seconds, total_gb):
    """Whether a cathar render holding `cathar_need_gb` may run beside the APL chain on groups up to `apl_seconds`:
    both peaks together within the RAM the machine leaves to jobs (`ram_budget_gb`); never when the RAM is unknown."""
    budget = ram_budget_gb({"ram_gb": total_gb})
    if budget is None:
        return False
    return cathar_need_gb + apl_render_peak_gb(apl_seconds, total_gb) <= budget


def _own_ram_gb(mode, hours, longest_s=None):
    """One process's need without the margin: cathar's declip slope for cathar, the shared slope otherwise."""
    kind = mode_class(mode)
    if kind == "cpu":
        return OTHER_BASE_RAM_GB + cathar_declip_ram_gb(hours * 3600, longest_s)
    return (NEURAL_BASE_RAM_GB if kind == "neural" else OTHER_BASE_RAM_GB) + RAM_GB_PER_HOUR * hours


def slots(mode, host):
    """The jobs the mode's own resource allows on `host`: cores for cathar and FFmpeg, GPU memory
    for the neural modes (1 without a GPU)."""
    kind = mode_class(mode)
    if kind == "cpu":
        return host["cores"]
    if kind == "ffmpeg":
        return host["cores"] // FFMPEG_CORES_PER_JOB
    return int(max(host["vram_gb"] - VRAM_RESERVE_GB, 0.0) // (NEURAL_VRAM_GB * processes_per_file()))


def job_count(setting, mode, file_count, host):
    """The parallel jobs for `file_count` files: `auto` from `slots`, an integer as given; at
    least 1, at most the files and MAX_JOBS."""
    count = slots(mode, host) if setting == AUTO else setting
    return max(1, min(count, file_count, MAX_JOBS))


def two_pass_job_count(count, setting, two_pass):
    """`count` capped at 1 while two-pass is on (the user, 2026-12-02); an explicit setting above 1
    is said once at INFO. With two-pass off, `count` as given."""
    if not two_pass:
        return count
    if setting != AUTO and setting > 1:
        logging.getLogger(__name__).info(
            "batch_jobs %s capped at 1: two-pass restoration restores a batch one file at a time until parallel "
            "batches are measured for it (two_pass_enable)",
            setting,
        )
    return 1


def describe(host):
    """One line naming the hardware read."""
    ram = "unknown" if host["ram_gb"] is None else f"{host['ram_gb']:.0f} GB"
    return f"{host['cores']} physical cores, {ram} RAM, {host['vram_gb']:.0f} GB GPU memory"


class MemoryGate:
    """Holds a file back until its RAM need fits beside the files already running.

    A file that needs more than the whole budget still runs, alone: the gate admits anything
    while no file holds memory. Without a budget (RAM unknown) every file is admitted. The gate
    counts its holders and reads empty by that count, never by the balance: overlapping
    fractional needs subtracted one by one can leave a float residue that would hold a file
    larger than the budget back forever.
    """

    def __init__(self, budget_gb):
        import threading

        self.budget_gb, self.used_gb, self.holders, self.running = budget_gb, 0.0, 0, 0
        self._cond = threading.Condition()

    @contextlib.contextmanager
    def started(self):
        """Counts a holder whose child runs (past the free-memory wait) while the block lasts."""
        with self._cond:
            self.running += 1
        try:
            yield
        finally:
            with self._cond:
                self.running -= 1

    def fits(self, need_gb):
        """Whether a file needing `need_gb` may start now."""
        return self.budget_gb is None or self.holders == 0 or self.used_gb + need_gb <= self.budget_gb

    def acquire(self, need_gb):
        """Waits until `need_gb` fits, then holds it."""
        with self._cond:
            self._cond.wait_for(lambda: self.fits(need_gb))
            self.used_gb += need_gb
            self.holders += 1

    def release(self, need_gb):
        """Gives `need_gb` back and wakes the files waiting for it; the last holder leaves the gate at 0."""
        with self._cond:
            self.holders -= 1
            self.used_gb = max(self.used_gb - need_gb, 0.0) if self.holders else 0.0
            self._cond.notify_all()
