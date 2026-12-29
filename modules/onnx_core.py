"""The neural models' heavy part on an AMD card (`modules/amd_gpu.py`); everything around it stays on the processor.

A loaded separator's network is traced once into `models/webgpu/`, under a name that carries a digest of its weights and
settings (a replaced checkpoint is traced and checked anew), and run there from then on. The first time a card
runs a network, one block of noise is computed on both the card and the processor: a card whose answer is further than
MIN_MATCH_DB from the processor's, or that is slower, is refused, and the restoration goes on as it did without it
(`amd_gpu: "on"` keeps a slow one). A block the
graph was not traced for (a clip shorter than the model's window), or a card that fails in the middle, is computed by
the processor too, so a card can only make a restoration faster.
"""

import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np

from . import amd_gpu
from . import config as cfg
from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .utils import log_msg

# Raised when the traced graph changes, so an older file is traced again.
REVISION = 1
OPSET = 17
# The card's answer against the processor's: the energy of the difference under the signal's.
MIN_MATCH_DB = 60.0
PROBE_SEED = 7
TIMED_RUNS = 3


class CardRunner:
    """A network's blocks on the card: None for a block of another shape, and for every block once the card failed."""

    def __init__(self, session, shape):
        self.session = session
        self.shape = tuple(shape)

    def __call__(self, block):
        if self.session is None or tuple(block.shape[1:]) != self.shape[1:]:
            return None
        torch = _torch()
        try:
            parts = [self.session.run(None, {"x": part})[0] for part in np.split(block.detach().cpu().numpy(), len(block))]
        except Exception as exc:  # a lost device or too little card memory; the processor computes the block
            log_msg(f"    [AMD GPU] The card failed ({exc}); the processor goes on.", level="WARNING")
            self.session = None
            return None
        return torch.from_numpy(np.concatenate(parts))


def _torch():
    return importlib.import_module("torch")


def accelerate(separator, model_name, models_dir):
    """Moves the loaded `separator`'s network to the AMD card when there is one that computes it right."""
    if amd_gpu.device() is None:
        return
    try:
        _accelerate(separator.model_instance, Path(model_name).stem, Path(models_dir) / amd_gpu.FOLDER)
    except Exception as exc:
        _stays(model_name, exc)


def _accelerate(instance, stem, folder):
    if hasattr(instance, "_ensure_model_loaded"):
        _accelerate_when_loaded(instance, stem, folder)
        return
    from . import roformer_core

    model = instance.model_run
    if roformer_core.is_roformer(model):
        frames = int(instance.model_data_cfgdict.inference.dim_t)
        core = roformer_core.RoformerCore(model).eval()
        shape = (1, frames, sum(core.band_split.dim_inputs))
        # The number of attention heads is in the settings alone: the weights' shapes do not tell it.
        digest = _digest(core, str(instance.model_data_cfgdict))
        run = runner(core, shape, f"{stem}_{digest}", folder, roformer_core.traceable)
        if run is not None:
            roformer_core.install(model, core, run)


def _accelerate_when_loaded(instance, stem, folder):
    """The VR models load their weights at the first separation: their network moves to the card right after that."""
    load = instance._ensure_model_loaded
    moved = []

    def load_and_move(*args, **kwargs):
        load(*args, **kwargs)
        model = instance.model_run
        if model in moved:
            return
        moved[:] = [model]
        try:
            shape = (1, 2, model.output_bin, instance.window_size)
            _install_vr(model, runner(model.eval(), shape, f"{stem}_{_digest(model)}", folder))
        except Exception as exc:
            _stays(stem, exc)

    instance._ensure_model_loaded = load_and_move


def _digest(network, settings=""):
    """12 hex digits that name the loaded weights and `settings`, wherever they came from and whatever their file's name."""
    digest = hashlib.sha256(settings.encode("utf-8"))
    for key, values in sorted(network.state_dict().items()):
        digest.update(f"{key}{tuple(values.shape)}".encode("utf-8"))
        digest.update(values.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:12]


def _stays(stem, exc):
    """Says why a network stays on the processor; running out of memory fails the file as everywhere else."""
    reraise_unrecoverable(exc)
    log_msg(f"    [AMD GPU] {stem} stays on the processor ({type(exc).__name__}: {exc}).", level="WARNING")


def _install_vr(model, run):
    """Points a VR network's forward pass at the card."""
    if run is None:
        return
    own = model.forward

    def forward(block):
        masks = run(block)
        return own(block) if masks is None else masks

    model.forward = forward


def runner(network, shape, stem, folder, traceable=None):
    """The `CardRunner` of `network` at `shape`, traced and checked the first time; None when the card gets it wrong."""
    path = folder / f"{stem}_{'x'.join(str(size) for size in shape)}_r{REVISION}.onnx"
    if not path.is_file():
        log_msg(f"    [AMD GPU] Preparing {stem} for {amd_gpu.name()} (once)...")
        _trace(network, shape, path, traceable)
    run = CardRunner(amd_gpu.session(path), shape)
    return run if _accepted(_checked(path, network, run, shape), stem) else None


def _accepted(check, stem):
    """Whether the card's `(match in dB, speed)` lets it run the network; says so either way."""
    match_db, speedup = check
    if match_db < MIN_MATCH_DB:
        log_msg(f"    [AMD GPU] {amd_gpu.name()} computes {stem} wrong ({match_db:.0f} dB); the processor is used.", level="WARNING")
        return False
    if speedup < 1.0 and cfg.AMD_GPU != "on":
        log_msg(f"    [AMD GPU] {amd_gpu.name()} is slower than the processor on {stem} ({speedup:.1f}x); the processor is used.")
        return False
    log_msg(f"    [AMD GPU] {stem} runs on {amd_gpu.name()}, {speedup:.1f}x the processor's speed.")
    return True


def _trace(network, shape, path, traceable):
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    probe = torch.zeros(shape)
    with torch.no_grad(), atomic_target(path, unique=True) as partial:
        # The rotary tables are built and kept on a first pass; built during the trace they come out malformed.
        network(probe)
        arguments = {"dynamo": False, "opset_version": OPSET, "input_names": ["x"], "output_names": ["y"]}
        if traceable is None:
            torch.onnx.export(network, (probe,), str(partial), **arguments)
            return
        with traceable(network):
            torch.onnx.export(network, (probe,), str(partial), **arguments)


def _verdicts(record):
    """The stored verdicts by card; none when the record is missing or damaged, so the card is measured again."""
    try:
        known = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return known if isinstance(known, dict) else {}


def _checked(path, network, run, shape):
    """`[match in dB, speed over the processor's]` of the card on one block of noise, kept per card beside the graph."""
    record = path.with_suffix(".json")
    known = _verdicts(record)
    card = amd_gpu.name()
    if card not in known:
        known[card] = _check(network, run, shape)
        with atomic_target(record, unique=True) as partial:
            Path(partial).write_text(json.dumps(known), encoding="utf-8")
    amd_gpu.went_by(record, json.dumps(known))
    return known[card]


def _check(network, run, shape):
    torch = _torch()
    probe = torch.from_numpy(np.abs(np.random.default_rng(PROBE_SEED).normal(0.0, 1.0, shape)).astype(np.float32))
    # The first block compiles the card's shaders, so it is not timed.
    if run(probe) is None:
        raise RuntimeError("the card could not compute a block")
    with torch.no_grad():
        (expected, processor_s), (answer, card_s) = _timed(network, probe), _timed(run, probe)
    if answer is None:
        raise RuntimeError("the card could not compute a block")
    return [_match_db(answer, expected), round(processor_s / card_s, 2)]


def _timed(compute, block):
    """`(answer, the fastest run's seconds)` over TIMED_RUNS: one run alone read the same card 0.3x and 42x."""
    seconds = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        answer = compute(block)
        seconds.append(time.perf_counter() - start)
    return answer, min(seconds)


def _match_db(answer, expected):
    """How far the energy of the difference sits under the signal's, in dB; 0 for an answer that is not all numbers."""
    error = float(((answer - expected) ** 2).mean()) / (float((expected**2).mean()) + 1e-20)
    return round(float(-10.0 * np.log10(error + 1e-20)), 1) if np.isfinite(error) else 0.0
