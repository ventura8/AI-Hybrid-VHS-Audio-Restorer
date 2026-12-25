"""The local step's one-scene skip for the two-pass confirmation driver (`confirm_two_pass_presets.py`).

With `two_pass_one_scene_regions` off, a tape pass 1 reads as one scene takes the single pass, and a key that only
two-pass reads (the defect-map repairs: `two_pass_notch_spans`, `two_pass_buzz_repair`, `two_pass_buzz_template`,
`two_pass_whole_repair`) cannot reach it, so its candidate render is the same audio whichever of those keys a screen
sets. The local step renders all 18 local tapes for every screen; with this skip a one-scene tape's candidate render is
reused from an earlier screen when the tape's fingerprint matches, and only rendered when none does (its render then
seeds the pool).

The fingerprint of a one-scene tape is the SHA-256 of: the candidate checkout's commit and its uncommitted change to
the code paths, the candidate's config with no `--feature` key (the presets, the search settings and the mode kept),
the run's mode and the light copy's own bytes. Equal fingerprints mean the same code, settings and source; the
features are left out because none of the allowed keys acts on a one-scene tape. A reused render is scored like a
fresh one, so the verdict reads the same files it would have read.

The skip is refused (every tape rendered as before) unless every `--feature` key is one of SKIP_KEYS, none is in
`confirm_presets_inputs.SINGLE_PASS_KEYS` or names wow, declip, control curves or the tracked print (each acts on a
one-scene tape), no preset or search is set and every input is not rendered anyway (`--all-inputs`, or
`two_pass_one_scene_regions` on in either side's configuration, the default since v1.5.2: such a tape then takes the
planned renders, which those keys reach). A tape whose scene count is not exactly 1 (2+ or an error entry) is always
rendered.
"""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from scripts import confirm_presets_mode as mode_settings
from scripts.confirm_presets_inputs import SINGLE_PASS_KEYS, render_failure_count
from scripts.confirm_presets_plumbing import GIT_TIMEOUT_S, tool
from scripts.render_receipts import available, pending

SKIP_KEYS = ("two_pass_notch_spans", "two_pass_buzz_repair", "two_pass_buzz_template", "two_pass_whole_repair")
REFUSED_FRAGMENTS = ("wow", "declip", "control_curve", "control_table", "control_audibility", "tracked_print")
CODE_PATHS = ("modules", "scripts", "restore_audio_hybrid.py")
POOL_DIR = "local_one_scene"
RECORD = "fingerprint.json"
REUSED = "one_scene_reused.json"


def refused(key):
    """Whether `key` may act on a one-scene tape (a single-pass key, or wow, declip, control curves, tracked print)."""
    return key in SINGLE_PASS_KEYS or any(fragment in key for fragment in REFUSED_FRAGMENTS)


def skippable(features, presets, search_tag, all_inputs):
    """Whether the run's candidate may reuse one-scene renders: allowed `features` only, no preset, search or
    `--all-inputs`."""
    keys = list(features)
    plain = not (presets or search_tag or all_inputs)
    return plain and bool(keys) and all(map(allowed, keys))


def allowed(key):
    """Whether `key` is one of SKIP_KEYS and reaches no one-scene tape."""
    return key in SKIP_KEYS and not refused(key)


def one_scene_names(names, counts):
    """The names of `names` pass 1 read as exactly one scene."""
    return [name for name in names if counts.get(name) == 1 and not isinstance(counts.get(name), bool)]


def file_sha256(path):
    """The SHA-256 of `path`'s bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo, *args):
    """`git -C repo args`' standard output; a failing git stops the run."""
    done = subprocess.run(
        [tool("git"), "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=GIT_TIMEOUT_S,
        check=True,
    )
    return done.stdout


def code_state(repo):
    """The candidate checkout's commit and the SHA-256 of its uncommitted diff over CODE_PATHS."""
    head = _git(repo, "rev-parse", "HEAD").strip()
    diff = _git(repo, "diff", "HEAD", "--", *CODE_PATHS)
    others = _git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *CODE_PATHS)
    untracked = {name: file_sha256(Path(repo) / name) for name in others.split("\0") if name.endswith(".py")}
    return {"head": head, "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(), "untracked": untracked}


def _preserved_extraction(folder, source):
    """The app's extracted source retained after a failed incumbent render."""
    return folder / f".temp_work_{source.stem.strip()}" / "original.wav"


def _source_target(folder, digest):
    return folder.with_name(f"{folder.name}_{digest}")


def _unsafe_extraction(folder, source, output):
    return _preserved_extraction(folder, source).is_file() and available(output) is None


def _unused_folder(staged, output):
    return not any((staged.is_file(), output.exists(), pending(output)))


def incumbent_target(folder, source, suffix):
    """An unverified extraction or replaced source gets a source-digested folder."""
    staged = folder / source.name
    output = folder / f"{source.stem}{suffix}.mkv"
    digest = file_sha256(source)
    if _unsafe_extraction(folder, source, output):
        return _source_target(folder, digest)
    if _unused_folder(staged, output):
        return folder
    if staged.is_file() and file_sha256(staged) == digest:
        return folder
    return _source_target(folder, digest)


def source_key(paths):
    """Digest the named inputs independently of the selected half, so halves can still be combined."""
    hashes = [_source_identity(path) for path in paths]
    return hashlib.sha256(json.dumps(hashes).encode("utf-8")).hexdigest()


def _source_identity(path):
    """Distinguish an unmapped IA excerpt from a mapped but missing file."""
    if path is None:
        return None
    return path.name, file_sha256(path) if path.is_file() else None


def fingerprint(state, base_config, mode, source):
    """The one-scene render's fingerprint: code `state`, the featureless `base_config`, `mode` and `source`'s bytes."""
    payload = {
        **state,
        "config_sha256": hashlib.sha256(base_config.encode("utf-8")).hexdigest(),
        "mode": mode,
        "source_sha256": file_sha256(source),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest(), payload


def pool_entry(work, digest):
    """The pool folder of fingerprint `digest` under the work root."""
    return Path(work) / POOL_DIR / digest[:24]


def _place(src, dst):
    """Hardlinks `src` to `dst` (a copy across volumes), through a temporary name so a partial file never shows."""
    tmp = dst.with_name(dst.name + ".part")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def reuse(entry, output_name, cand):
    """Places the pool's render of `entry` in `cand` as `output_name`; False when the pool holds none or `cand` has one."""
    held = entry / output_name
    if (cand / output_name).is_file() or not (held.is_file() and (entry / RECORD).is_file()):
        return False
    cand.mkdir(parents=True, exist_ok=True)
    _place(held, cand / output_name)
    return True


def seed(entry, output_name, cand, payload):
    """Copies a fresh one-scene render of `cand` into the pool (once), with its fingerprint's inputs."""
    fresh = cand / output_name
    if (entry / RECORD).is_file() or not fresh.is_file() or pending(fresh):
        return False
    entry.mkdir(parents=True, exist_ok=True)
    _place(fresh, entry / output_name)
    (entry / RECORD).write_text(json.dumps(payload, sort_keys=True, indent=1), encoding="utf-8")
    return True


class LocalSkip:
    """One run's one-scene skip: the fingerprints of its one-scene tapes and the pool they are reused from."""

    def __init__(self, work, state, base_config, mode):
        self.work, self.state, self.base_config, self.mode = Path(work), state, base_config, mode
        self.prints = {}

    def add(self, name, source):
        """Fingerprints one-scene tape `name` from its light copy `source`."""
        self.prints[name] = fingerprint(self.state, self.base_config, self.mode, source)

    def entry(self, name):
        """The pool folder of `name`'s fingerprint."""
        return pool_entry(self.work, self.prints[name][0])

    def before(self, cand, suffix):
        """Reuses every pooled one-scene render into `cand`; returns the names reused."""
        return [name for name in self.prints if reuse(self.entry(name), f"{name}{suffix}.mkv", cand)]

    def after(self, cand, suffix):
        """Seeds the pool with the one-scene renders `cand` now holds; returns the names seeded."""
        return [name for name, (_digest, payload) in self.prints.items() if seed(self.entry(name), f"{name}{suffix}.mkv", cand, payload)]

    def record(self, cand, reused, seeded):
        """Writes `cand/one_scene_reused.json`: which one-scene tapes were reused and which seeded, with fingerprints."""
        held = {
            name: {"fingerprint": digest, "reused": name in reused, "seeded": name in seeded}
            for name, (digest, _payload) in self.prints.items()
        }
        (Path(cand) / REUSED).write_text(json.dumps(held, sort_keys=True, indent=1), encoding="utf-8")


def render_local(ctx, cand, presets, names, driver):
    """Renders the candidate's local tapes into `cand` with `driver`'s render_folder, reusing pooled one-scene renders
    where the run allows it."""
    skip = for_run(ctx, presets, names, driver)
    suffix = mode_settings.suffix(ctx)
    reused = skip.before(cand, suffix) if skip else []
    if reused:
        ctx.log(f"local: {len(reused)} one-scene tapes reused by fingerprint: {', '.join(reused)}")
    failures = render_failure_count(ctx)
    driver.render_folder(ctx, cand, ctx.candidate, driver.candidate_config(ctx, presets), names)
    if skip and render_failure_count(ctx) == failures:
        skip.record(cand, reused, skip.after(cand, suffix))


def for_run(ctx, presets, names, driver):
    """The run's LocalSkip over the local tapes pass 1 reads as one scene, or None when the run refuses the skip."""
    if not skippable(ctx.features.overrides(), presets, ctx.search.tag(), ctx.all_inputs):
        return None
    mode = mode_settings.of(ctx)
    skip = LocalSkip(ctx.work, code_state(ctx.candidate), driver.config_text(ctx.candidate, presets, ctx.search, None, mode), mode)
    for name in one_scene_names(names, driver.night_scene_counts(ctx, names, "local")):
        skip.add(name, ctx.night / "src" / f"{name}.mkv")
    return skip
