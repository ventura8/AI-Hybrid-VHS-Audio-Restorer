#!/usr/bin/env python3
"""Validate restored outputs against their source the way a listener would.

    validate_restoration.py SOURCE LABEL=PATH [LABEL=PATH ...] [--outputs-dir DIR]
        [--windows 15 --hop 7.5] [--metrics all|dsp,stems,speech,mos]
        [--report out.json] [--markdown out.md] [--listen-dir DIR --worst 3]
        [--language ro] [--device cuda] [--cache-dir experiments/quality_cache]
        [--gates gates.json] [--align-method gcc_phat_spans|xcorr_head] [--align-prior-ms 4.97]

SOURCE and every PATH may be a video (audio is extracted once into the cache) or a WAV.
With --outputs-dir the outputs are found next to the source by the mode suffixes
(`<stem>_Cathar_Cleaned.*` -> cathar, `<stem>_PureLinear_Cleaned.*` -> apl, ...).
"""

import argparse
import importlib
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Run as a file, the repository root is on sys.path only after the insert above, so the project's modules load here.
OUTPUT_SUFFIX_BY_MODE = importlib.import_module("modules.config").OUTPUT_SUFFIX_BY_MODE
confined_path = importlib.import_module("scripts.cli_paths").confined_path
gates_mod = importlib.import_module("scripts.restoration_quality.gates")
listening = importlib.import_module("scripts.restoration_quality.listening")
report = importlib.import_module("scripts.restoration_quality.report")
runner = importlib.import_module("scripts.restoration_quality.runner")

LABEL_BY_SUFFIX = {suffix: mode for mode, suffix in OUTPUT_SUFFIX_BY_MODE.items()}
LABEL_BY_SUFFIX["_PureLinear_Cleaned"] = "apl"


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("outputs", nargs="*", help="LABEL=PATH pairs")
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--windows", type=float, default=15.0)
    parser.add_argument("--hop", type=float, default=7.5)
    parser.add_argument("--metrics", default="all")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--listen-dir", type=Path, default=None)
    parser.add_argument("--worst", type=int, default=3)
    parser.add_argument("--language", default="ro")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", type=Path, default=Path("experiments/quality_cache"))
    parser.add_argument("--gates", type=Path, default=None)
    parser.add_argument(
        "--align-method",
        choices=runner.ALIGN_METHODS,
        default=None,
        help="the aligner (default: AI_RESTORE_ALIGN_METHOD, else gcc_phat_spans); xcorr_head reproduces scores before 2026-10-11",
    )
    parser.add_argument(
        "--align-prior-ms",
        type=float,
        default=None,
        help="an expected lag that breaks ties and trims a pair the aligner abstains on (the mux delays outputs by 4.97 ms)",
    )
    parser.add_argument(
        "--merge-into",
        type=Path,
        default=None,
        help="an earlier --report JSON: the families scored now replace theirs in it (the rest is kept), verdicts re-read",
    )
    return parser.parse_args(argv)


# The path arguments, each checked where it is used (scripts/cli_paths.py): inside the
# repository, the temp directory or a root in AI_RESTORE_DATA_ROOTS; inputs must exist.
_INPUT_PATHS = ("source", "outputs_dir", "gates", "merge_into")
_OUTPUT_PATHS = ("report", "markdown", "listen_dir", "cache_dir")


def _confined(args):
    """`args` with every path argument confined; the LABEL=PATH outputs are confined and must exist."""
    for name in _INPUT_PATHS + _OUTPUT_PATHS:
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, confined_path(value, f"--{name.replace('_', '-')}", must_exist=name in _INPUT_PATHS))
    args.outputs = [
        f"{label}={confined_path(path, f'output {label}', must_exist=True)}"
        for label, _eq, path in (item.partition("=") for item in args.outputs)
    ]
    return args


def _merged(result, args, gates):
    """`result` merged into the stored report named by --merge-into, or `result` itself."""
    if not args.merge_into or not args.merge_into.exists():
        return result
    import json

    from scripts.tune_restoration import merge_families

    stored = json.loads(args.merge_into.read_text(encoding="utf-8"))
    return merge_families(stored, result, _families(args.metrics), gates)


def _outputs_from_dir(source, outputs_dir):
    """`{label: path}` for every mode output beside the source."""
    stem = Path(source).stem
    found = {}
    for candidate in sorted(Path(outputs_dir).iterdir()):
        if not candidate.stem.startswith(stem) or candidate.is_dir():
            continue
        suffix = candidate.stem[len(stem) :]
        if suffix in LABEL_BY_SUFFIX:
            found[LABEL_BY_SUFFIX[suffix]] = candidate
    return found


def _outputs(args):
    outputs = {label: Path(path) for label, _eq, path in (item.partition("=") for item in args.outputs)}
    if args.outputs_dir:
        outputs.update(_outputs_from_dir(args.source, args.outputs_dir))
    if not outputs:
        raise SystemExit("no outputs given: pass LABEL=PATH or --outputs-dir")
    return outputs


def _families(spec):
    return runner.ALL_FAMILIES if spec == "all" else tuple(part.strip() for part in spec.split(",") if part.strip())


def _seconds(milliseconds):
    """`--align-prior-ms` in seconds, None when it was not given."""
    return None if milliseconds is None else milliseconds / 1000.0


def main(argv=None):
    args = _confined(_parse_args(argv))
    gates = gates_mod.load_gates(args.gates) if args.gates else gates_mod.GATES
    registry = runner.ModelRegistry(device=args.device)
    result, cards = runner.score_variants(
        args.source,
        _outputs(args),
        cache_dir=args.cache_dir,
        gates=gates,
        windows=args.windows,
        hop=args.hop,
        families=_families(args.metrics),
        registry=registry,
        language=args.language,
        align_method=args.align_method,
        align_prior_s=_seconds(args.align_prior_ms),
        memo=not args.listen_dir,
    )
    listen_index = listening.render_listening_set(result, cards, args.listen_dir, count=args.worst) if args.listen_dir else None
    result = _merged(result, args, gates)
    if args.report:
        runner.write_result(result, args.report)
    if args.markdown:
        report.write_markdown(result, args.markdown, listen_index)
    print(report.render_markdown(result, listen_index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
