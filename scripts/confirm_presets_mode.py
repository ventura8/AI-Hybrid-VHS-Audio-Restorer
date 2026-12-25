"""The process mode both sides of the two-pass confirmation render in (`--mode auto|cathar`).

The driver (`scripts/confirm_two_pass_presets.py`) renders `process_mode: auto` by default, so a key that only cathar
reads (`cathar_declip_threshold_mode`, `cathar_declip_first`) ties wherever auto picks APL. `--mode cathar` renders the
incumbent and the candidate in `process_mode: cathar` (`*_Cathar_Cleaned`). A cathar run never shares a render with an
auto run, and `--mode auto` keeps every path, key and byte it had before the switch existed:

- the incumbent's config carries `process_mode: "cathar"` and its provenance key a `"mode": "cathar"` entry, so its
  folder is `incumbent_<key>` under a key no auto run makes;
- the overnight test's stored renders (night/fix, night/new) are auto renders and are never read;
- the rv2 baseline set is `<kind>_v151_base_cathar` (tune_restoration's runs/cathar__<kind>_incumbent);
- the held-out incumbent is `<holdout-root>/incumbent_cathar`;
- the run folder is tagged `cathar` (`<presets>_cathar_feat-...`);
- a baseline pre-render's marker is `baseline_cathar_<set>.done` (`marker`), an auto one's `baseline_<set>.done`.
"""

import re

AUTO, CATHAR = "auto", "cathar"
MODES = (AUTO, CATHAR)
SUFFIXES = {AUTO: "_Auto_Cleaned", CATHAR: "_Cathar_Cleaned"}


def add_argument(parser):
    """The driver's `--mode` option."""
    parser.add_argument("--mode", choices=MODES, default=AUTO, help="process_mode both sides render in (default auto)")


def from_args(args):
    return getattr(args, "mode", None) or AUTO


def of(ctx):
    """The run's mode (`auto` for a context made before the switch existed)."""
    return getattr(ctx, "mode", None) or AUTO


def suffix(ctx):
    """The output suffix of the run's mode."""
    return SUFFIXES[of(ctx)]


def is_auto(ctx):
    return of(ctx) == AUTO


def apply(text, mode):
    """`text` (a config.yaml) with `process_mode` set to `mode`; unchanged for auto."""
    if mode == AUTO:
        return text
    text, count = re.subn(r"^process_mode:.*$", f'process_mode: "{mode}"', text, flags=re.M)
    if count != 1:
        raise SystemExit("config.yaml has no process_mode line")
    return text


def key(ctx, base):
    """A provenance key carrying the mode; unchanged for auto."""
    return base if is_auto(ctx) else {**base, "mode": of(ctx)}


def tag(ctx):
    """The run folder's mode tag: empty for auto."""
    return "" if is_auto(ctx) else of(ctx)


def base_set(ctx, kind):
    """The tune_restoration set the incumbent's rv2 renders live in."""
    return f"{kind}_v151_base" if is_auto(ctx) else f"{kind}_v151_base_{of(ctx)}"


def holdout_incumbent(ctx):
    """The held-out root's incumbent folder name."""
    return "incumbent" if is_auto(ctx) else f"incumbent_{of(ctx)}"


def marker(mode, name):
    """A baseline pre-render's completion marker for set `name`."""
    return f"baseline_{name}.done" if mode == AUTO else f"baseline_{mode}_{name}.done"
