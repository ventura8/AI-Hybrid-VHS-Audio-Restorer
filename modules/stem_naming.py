"""Stem filename matching and background-stem naming for separation outputs.

Split out of ``modules.processing`` to keep that module's maintainability
index at or above 20; ``modules.processing`` re-imports these helpers.
"""

import re

WAV_GLOB = "*.wav"

# audio-separator labels stems per model, not to one convention: BS-Roformer emits
# "(Vocals)"/"(Instrumental)", modern MelBand Roformers "(vocals)"/"(other)", and
# the crowd model - which the auto-scanner can select - "(crowd)"/"(other)". Matching
# only the first spelling made every other model fail stem detection outright.
FOREGROUND_STEM_TOKENS = ("vocals", "crowd", "speech", "dry")
BACKGROUND_STEM_TOKENS = ("instrumental", "background", "no vocals", "other")


def _matches_stem_token(path, tokens):
    """Checks a stem filename for any of the parenthesised labels a model may use."""
    name = path.name.lower()
    return any(f"({token})" in name for token in tokens)


def _collect_stem_candidates(separation_out_dir):
    """Scans directory for potential vocal and background stem outputs."""
    all_wavs = list(separation_out_dir.glob(WAV_GLOB))
    vocals = [path for path in all_wavs if _matches_stem_token(path, FOREGROUND_STEM_TOKENS)]
    background = [path for path in all_wavs if _matches_stem_token(path, BACKGROUND_STEM_TOKENS)]
    return vocals, background, all_wavs


def _is_missing_background_pair(v_files, b_files, all_wavs):
    """Determines whether background stem fallback should be invoked."""
    return not b_files and len(all_wavs) == 2 and bool(v_files)


def _fallback_background_candidates(v_files, b_files, all_wavs):
    """Provides fallback stem list when background filename naming diverges."""
    if _is_missing_background_pair(v_files, b_files, all_wavs):
        return [f for f in all_wavs if f != v_files[0]]
    return b_files


def _normalized_background_name(vocals):
    """Replaces a supported foreground label in a stem filename."""
    token_pattern = "|".join(re.escape(token) for token in FOREGROUND_STEM_TOKENS)
    new_name = re.sub(rf"\(({token_pattern})\)", "(Background)", vocals.name, count=1, flags=re.IGNORECASE)
    return None if new_name == vocals.name else new_name


def _rename_background_stem(background, new_path):
    """Renames a background stem while retaining the original on filesystem failure."""
    try:
        background.rename(new_path)
        return new_path
    except OSError:  # pragma: no cover
        return background


def _normalize_background_name(separation_out_dir, vocals, background):
    """Standardizes background stem filename to match vocal pairing."""
    if "(background)" in background.name.lower():
        return background

    new_name = _normalized_background_name(vocals)
    if new_name is None:
        return background
    new_path = separation_out_dir / new_name
    return background if new_path.exists() else _rename_background_stem(background, new_path)
