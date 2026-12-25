"""Two-pass setting presets (`modules/two_pass.py`): each enabled preset's render of a group, made in a child
process (`modules/two_pass_presets.py`) or reused from an earlier render with the same inputs.

`modules.two_pass` re-exports every name here and keeps the scan, the render and the engine check this module calls
through it.
"""

import functools
import hashlib
import json
import shutil
import sys
from importlib import metadata
from pathlib import Path
from stat import S_ISREG
from uuid import uuid4

from . import config as cfg
from . import memory_guard, model_switch, two_pass_cathar_auto, two_pass_region
from .two_pass_maps import timeline_enabled, write_timeline
from .two_pass_stamps import _plain, config_digest, fingerprint, fresh_dir
from .two_pass_timing import timed
from .utils import log_msg

# Files up to this size are hashed whole (the wrappers, configs); larger ones (weights) by size and a cached content hash.
CODE_HASH_MAX_BYTES = 1 << 20


def _tp():
    """`modules.two_pass`, imported late: it imports this module (and its names stay the ones tests patch)."""
    from . import two_pass

    return two_pass


def _engine_available(engine):
    """Whether `engine` can run here: the neural denoiser for APL, the binary for cathar."""
    from . import auto_scanner

    if engine == _tp().CATHAR:
        return auto_scanner._cathar_available()
    return auto_scanner._neural_denoiser_available()


def candidate_key(name, suffix):
    """Keep generated candidates distinct from ordinary presets even when a preset failed in one group.
    Compare without case for Windows paths. Preset names cannot contain a dot."""
    if name.casefold() in {preset.casefold() for preset in cfg.TWO_PASS_CANDIDATES}:
        return f"{name}.{suffix}"
    return name


def _preset_stamp(name, preset, strategy):
    """The fingerprint of a preset's render inputs: its name, engine and overrides, the strategy and the configuration;
    include code and weights for the effective model switch and weights for named model overrides."""
    overrides = preset.get("overrides")
    return fingerprint(name, preset, strategy, config_digest(overrides), *override_model_stamps(overrides, preset.get("engine")))


def _prepared_preset_stamp(name, preset, strategy):
    """The preset stamp, retired once more when only the child requests a timeline."""
    overrides = preset.get("overrides")
    stamp = _preset_stamp(name, preset, strategy)
    # Older children could reuse a render made without the timeline they requested.
    return fingerprint(stamp, "group-child-timeline") if _child_timeline(overrides) else stamp


def _child_timeline(overrides):
    """Whether this child needs a timeline that the parent did not prepare."""
    return not timeline_enabled() and timeline_enabled(overrides)


# The override keys that name APL's neural model by file name, after the switch's own key.
NAMED_MODEL_KEYS = ("apl_neural_model", "apl_music_neural_model")


def override_model_stamps(overrides, engine=None):
    """Stamp the effective switch, then each named model override. An empty switch disables inheritance."""
    overrides = overrides or {}
    # CONFIG retains the raw YAML values. Only look up filenames inference accepts.
    names = (cfg._model_filename(key, overrides.get(key)) for key in NAMED_MODEL_KEYS)
    return _switched_stamp(overrides, engine) + [named_model_stamp(name) for name in names if name]


def _switched_stamp(overrides, engine):
    inherited = "" if engine == _tp().CATHAR else cfg.CONFIG.get(model_switch.SWITCH_KEY)
    switched = model_switch.normalize_switch(overrides.get(model_switch.SWITCH_KEY, inherited))
    return [model_code_stamp(switched)] if switched else []


def named_model_stamp(model):
    """The marks of an APL neural model's weights and of the settings the separator loads with them, from the folder it
    loads from (`denoise_model.model_store`), by the name as given, subfolders kept; "missing" for an absent file.

    An MDXC checkpoint's settings are its yaml (`_mdxc_config`); a UVR MDX '.onnx' or VR '.pth' model's are its entry in
    the store's UVR model data, keyed by the file's hash, stamped as that whole file (`UVR_MODEL_DATA`)."""
    try:
        return _named_model_marks(model)
    except (OSError, ValueError) as exc:
        return _unreadable_stamp("named APL model", exc)


def _named_model_marks(model):
    from .denoise_model import model_store

    name = Path(str(model))
    store = model_store()
    marks = _file_marks(store / name, name.as_posix())
    data_file = UVR_MODEL_DATA.get(name.suffix.lower())
    config = store / data_file if data_file else _mdxc_config(store, name)
    return marks + _file_marks(config, config.name) + [SEPARATOR_PACKAGE, separator_version()]


SEPARATOR_PACKAGE = "audio-separator"


@functools.lru_cache(maxsize=None)
def separator_version():
    """The installed audio-separator's version, read from its metadata without importing it; "missing" when absent.
    Its bundled models.json and loaders move with it, so a model's stamp carries it."""
    try:
        return metadata.version(SEPARATOR_PACKAGE)
    except metadata.PackageNotFoundError:
        return "missing"


# The UVR data file the separator reads an MDX ('.onnx') or VR ('.pth') model's settings from, by its hash.
UVR_MODEL_DATA = {".onnx": "mdx_model_data.json", ".pth": "vr_model_data.json"}
# The model lists the separator reads yaml names from: UVR's, cached in the store, and its own (separator.py).
MDXC_LISTS = ("mdx23c_download_list", "mdx23c_download_vip_list", "roformer_download_list")
UVR_LISTS_FILE = "download_checks.json"
# The order separator.py (audio-separator 0.44.5, lines 805-811) merges the lists in, by friendly name: UVR's three,
# then the package's mdx23c and roformer lists. The first friendly name holding a checkpoint names its yaml.
SEPARATOR_LIST_ORDER = (
    ("uvr", "mdx23c_download_list"),
    ("uvr", "mdx23c_download_vip_list"),
    ("uvr", "roformer_download_list"),
    ("package", "mdx23c_download_list"),
    ("package", "roformer_download_list"),
)


def _mdxc_config(store, name):
    """The yaml the separator loads for checkpoint `name`: the name its model lists give, read from the store root
    (separator.py loads it there); for an unlisted model `<stem>_config.yaml` or `<stem>.yaml`, in the store root or
    beside the weights. The first candidate when none exists."""
    from .denoise_model import CONFIG_SUFFIXES

    listed = _listed_yaml(store, name.name)
    if listed:
        return store / listed
    folders = list(dict.fromkeys([store, (store / name).parent]))
    configs = [folder / f"{name.stem}{suffix}" for folder in folders for suffix in CONFIG_SUFFIXES]
    return next(filter(_regular_file_stat, configs), configs[0])


def _listed_yaml(store, filename):
    """The yaml name the separator's model lists give checkpoint `filename`, or None when it is not listed."""
    names = [files[filename] for files in _mdxc_entries(store) if filename in files]
    return str(names[0]).rsplit("/", 1)[-1] if names else None


def _mdxc_entries(store):
    """Every MDXC entry ({checkpoint: yaml}) in the separator's merged order (`SEPARATOR_LIST_ORDER`): a friendly name
    listed twice keeps its first place and its last entry, as a dict update does."""
    tables = {"uvr": _read_json(Path(store) / UVR_LISTS_FILE), "package": _read_json(_package_models())}
    merged = {}
    for source, key in SEPARATOR_LIST_ORDER:
        merged.update(_dict(tables[source].get(key)))
    return [files for files in merged.values() if isinstance(files, dict)]


def _dict(value):
    return value if isinstance(value, dict) else {}


def _model_lists(store):
    """UVR's model list cached in the store, then audio-separator's own, each when readable."""
    return [table for table in (_read_json(Path(store) / UVR_LISTS_FILE), _read_json(_package_models())) if table]


@functools.lru_cache(maxsize=None)
def _package_models():
    """audio-separator's installed models.json, or None when the package is not installed; looked up once a run."""
    from importlib import util

    spec = util.find_spec("audio_separator")
    return Path(spec.origin).parent / "models.json" if spec and spec.origin else None


def _read_json(path):
    """Cache model lists by revision. An absent or invalid list is empty, but a failed read must reach the stamp."""
    try:
        path = Path(path)
        stat = path.stat()
    except (TypeError, FileNotFoundError, NotADirectoryError):
        return {}
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _JSON_CACHE:
        _JSON_CACHE[key] = _parse_json(path)
    return _JSON_CACHE[key]


def _parse_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


# The model lists of this run, parsed, by (path, size, mtime_ns).
_JSON_CACHE = {}


def configured_model_stamps(engine):
    """The configured switch and named APL models as one fingerprint part, preserving the switch-off stamp."""
    if engine == _tp().CATHAR:
        return []
    return [override_model_stamps(cfg.CONFIG, engine)]


def _regular_file_stat(path):
    """Only genuine absence can be reused. Path.is_file() can also hide errors such as a symlink loop."""
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat if S_ISREG(stat.st_mode) else None


def _file_marks(path, label=None):
    """A file's sha256 when small (code), else its size and content sha256 (weights), each hashed once per run;
    "missing" when absent."""
    path = Path(path)
    label = str(path.name) if label is None else label
    stat = _regular_file_stat(path)
    if stat is None:
        return [label, "missing"]
    if stat.st_size <= CODE_HASH_MAX_BYTES:
        return [label, _content_hash(path, stat)]
    return [label, stat.st_size, _content_hash(path, stat)]


# The weights' content hashes of this run, by (path, size, mtime_ns): each file is read at most once.
_HASH_CACHE = {}
HASH_CHUNK_BYTES = 1 << 24


def _content_hash(path, stat):
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _HASH_CACHE:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
                digest.update(block)
        _HASH_CACHE[key] = digest.hexdigest()
    return _HASH_CACHE[key]


def _model_files(model):
    """The code and weight files `model`'s render depends on."""
    from . import dfn_denoise, historical_music_denoise

    if model == model_switch.DFN3:
        folder = Path(dfn_denoise.MODEL_DIR)
        networks = [folder / f"{name}.onnx" for name in dfn_denoise.NETWORKS]
        return [Path(dfn_denoise.__file__), folder / dfn_denoise.CONFIG_NAME, *networks]
    weights = [Path(historical_music_denoise.MODEL_DIR) / name for name in historical_music_denoise.MODEL_FILES]
    return [Path(historical_music_denoise.__file__), historical_music_denoise.RUNNER, *weights]


def model_code_stamp(model):
    """The stamp of a switched model's wrapper code and weights: the code hashed, large weights by size and content."""
    try:
        marks = [_file_marks(path) for path in _model_files(model)]
        return marks if model == model_switch.DFN3 else marks + [venv_stamp()]
    except OSError as exc:
        return _unreadable_stamp(model, exc)


def _unreadable_stamp(model, exc):
    """Prevent reuse of both an earlier render and this attempt's possible fallback."""
    memory_guard.reraise_unrecoverable(exc)
    log_msg(f"    [Two-pass] Cannot fingerprint {model} ({type(exc).__name__}). Rendering without reuse.", level="WARNING")
    return ["unreadable", uuid4().hex]


def venv_stamp(venv_dir=None):
    """The historical U-Net's TensorFlow venv: its pyvenv.cfg and a hash of its installed distributions' names (each
    `*.dist-info` folder carries name and version), so an upgrade there invalidates a render; no file is read past
    pyvenv.cfg, so it stays fast. "missing" parts for an absent venv."""
    from . import historical_music_denoise

    venv = Path(venv_dir) if venv_dir else Path(historical_music_denoise.TOOL_DIR) / ".venv"
    names = sorted(p.name for pattern in VENV_DIST_GLOBS for p in venv.glob(pattern))
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest() if names else "missing"
    return _file_marks(venv / "pyvenv.cfg") + ["site-packages", digest]


# Where a venv's distributions sit: Windows' Lib/site-packages, POSIX lib/pythonX.Y/site-packages.
VENV_DIST_GLOBS = ("Lib/site-packages/*.dist-info", "lib/python*/site-packages/*.dist-info")


def preset_judged_seconds(group, rate):
    """The length of the group file, its padded pieces, in seconds at `rate`: what the preset length check counts.

    The per-group gate judges this padded file. The cluster gate (`two_pass_cluster_gate`) and the own-span judge
    (`two_pass_judge_own_span`) judge other spans and do not use this count yet.
    """
    return sum(hi - lo for lo, hi, _offset in group.pieces) / float(rate)


def _presets_wanted(group, rate):
    """Whether the group's presets can be rendered and judged: some enabled, an interpreter, a span the ear reads."""
    return bool(cfg.TWO_PASS_CANDIDATES) and children_judgeable(group, rate, ("Setting presets", "Presets"))


def children_judgeable(group, rate, labels):
    """Whether child renders of the group can run and be judged: an interpreter, a span the ear reads; `labels` name
    them in the two skip messages."""
    if getattr(sys, "frozen", False):
        log_msg(f"    [Two-pass] {labels[0]} need a Python interpreter; skipped in this build.")
        return False
    seconds = preset_judged_seconds(group, rate)
    if seconds < cfg.TWO_PASS_PRESET_MIN_S:
        log_msg(f"    [Two-pass] {labels[1]} skipped: the group's judged span ({seconds:.1f} s) is under {cfg.TWO_PASS_PRESET_MIN_S:g} s.")
        return False
    return True


@timed("group presets")
def add_presets(group, source, folder, rate):
    """Each enabled preset's render of the group, one child at a time, under the preset's name in `group.renders`.

    A preset whose engine cannot run here is skipped; one whose child fails is left out with a WARNING, so the gate
    chooses among what rendered. `two_pass_candidates: []` runs nothing, and neither does a group the ear cannot
    judge (`preset_judged_seconds` under `two_pass_preset_min_s`, the judge's 15 s window).
    """
    if not _presets_wanted(group, rate):
        return
    seen = _engine_render_keys(group, source)
    for name in cfg.TWO_PASS_CANDIDATES:
        preset = cfg.TWO_PASS_PRESETS[name]
        if _engine_runs(name, preset["engine"]) and _serves_group(group, source, name, preset):
            _preset_or_reuse(group, (source, folder), name, preset, seen)


def _engine_runs(name, engine):
    """Whether preset `name`'s engine is one the mode takes and is installed; a skipped one is logged."""
    if not two_pass_region.takes_engine(engine):
        log_msg(f"    [Two-pass] Preset {name}: {engine} is not this mode's engine; skipped.")
        return False
    if not _tp()._engine_available(engine):
        log_msg(f"    [Two-pass] Preset {name}: {engine} is not installed; skipped.")
        return False
    return True


def _serves_group(group, source, name, preset):
    """Whether a model preset's switched model (`model_<name>`, modules/model_switch.py) serves the group's material;
    any other preset does. One that does not is skipped and logged."""
    model = str(preset["overrides"].get(model_switch.SWITCH_KEY) or "")
    if not model:
        return True
    engine = preset["engine"]
    group.strategies[engine] = group.strategies.get(engine) or _tp()._scanned(group, source, engine)
    if model_switch.serves(model, group.strategies[engine], cfg.CONFIG.get("apl_music_persistence_min", 0.05)):
        return True
    log_msg(f"    [Two-pass] Preset {name}: {model} does not serve this group's material; skipped.")
    return False


def render_key(engine, overrides, strategy, source):
    """The full inputs of a render: the engine, the overlay applied to the complete resolved configuration (not
    `config_digest`, which leaves keys out), the strategy and the source's bytes. Equal keys render equal bytes."""
    from . import two_pass_presets as presets

    return fingerprint(engine, presets.overlay(cfg.CONFIG, overrides), _plain(strategy), _tp().file_sha256(source))


def _engine_render_keys(group, source):
    """`{render_key: name}` of the group's engine renders made with the configuration as it is (the incumbent span
    is not one: it is cut from another file)."""
    return {
        _tp().render_key(engine, {}, group.strategies[engine], source): engine
        for engine in (_tp().APL, _tp().CATHAR)
        if engine in group.renders and engine in group.strategies
    }


def _preset_or_reuse(group, where, name, preset, seen):
    """The preset's render, or the earlier render whose key it shares (the same inputs, so the same bytes);
    `where` is `(source, folder)`."""
    source, folder = where
    engine = preset["engine"]
    group.strategies[engine] = group.strategies.get(engine) or _tp()._scanned(group, source, engine)
    key = _tp().render_key(engine, preset["overrides"], group.strategies[engine], source)
    if key in seen:
        group.renders[name], group.strategies[name] = group.renders[seen[key]], group.strategies[engine]
        log_msg(f"    [Two-pass] Preset {name}: the same render inputs as {seen[key]}; its render is reused.")
        return
    render_preset(group, source, folder, name, preset)
    if name in group.renders:
        seen[key] = name


def render_preset(group, source, folder, name, preset):
    """One preset's render into `group.renders[name]`; any failure, preparation included, logs a WARNING and adds
    nothing."""
    try:
        group.renders[name] = _preset_render(group, source, folder, name, preset)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: preset {name} failed ({exc}); left out of the gate.", level="WARNING")
        return
    group.strategies[name] = group.strategies[preset["engine"]]


def _unfinished_cleared(preset_dir, read_result):
    """`preset_dir`, emptied unless its child recorded a finished render (`rendered.txt`).

    A child killed mid-render leaves half-written files, and every stage skips on an existing file name, so a resume
    would otherwise reuse them.
    """
    if preset_dir.exists() and read_result(preset_dir) is None:
        shutil.rmtree(preset_dir)
    return preset_dir


def _preset_render(group, source, folder, name, preset):
    """Scans (once per engine), prepares the preset's folder and renders it in a child; returns the restored WAV."""
    from . import two_pass_presets as presets

    engine = preset["engine"]
    strategy = group.strategies.get(engine) or _tp()._scanned(group, source, engine)
    group.strategies[engine] = strategy
    stem = presets.candidate_stem(name)
    preset_dir = _unfinished_cleared(folder / f"preset_{stem}", presets.read_result)
    preset_dir = fresh_dir(preset_dir, _prepared_preset_stamp(name, preset, _plain(strategy)))
    if _child_timeline(preset["overrides"]):
        write_timeline(folder.parent, folder, group.pieces, preset["overrides"])
    presets.seed_from(folder, preset_dir, engine)
    overlay = presets.write_overlay(preset_dir, cfg.CONFIG, two_pass_cathar_auto.carried(model_switch.marked(preset["overrides"])))
    return presets.run_child(source, preset_dir, engine, strategy, overlay, folder.parent / "stage_cache")
