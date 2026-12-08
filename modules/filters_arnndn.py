"""RNNoise (.rnnn) model store for the ARNNDN speech filter.

Resolves a model by bare filename inside the package-anchored model store, verifies
it against its pinned SHA-256 digest, and auto-downloads a known model over HTTPS.
"""

import hashlib
import http.client
import urllib.parse
from pathlib import Path

from .config import ARNNDN_MODEL
from .utils import MODELS_DIR, log_msg
from .version import __version__

ARNNDN_REMOTE_HOST = "raw.githubusercontent.com"
ARNNDN_REMOTE_PATH_PREFIX = "/GregorR/rnnoise-models/master"

ARNNDN_MODEL_SUBDIR_MAP = {
    "cb.rnnn": "conjoined-burgers-2018-08-28/cb.rnnn",
    "bd.rnnn": "beguiling-drafter-2018-08-30/bd.rnnn",
    "lq.rnnn": "leavened-quisling-2018-08-31/lq.rnnn",
    "mp.rnnn": "marathon-prescription-2018-08-29/mp.rnnn",
    "sh.rnnn": "somnolent-hogwash-2018-09-01/sh.rnnn",
}

ARNNDN_MODEL_SHA256 = {
    "cb.rnnn": "f1357c4e5be9dee8467bead486dfced2d75b640c26ad0b594fa7f102322371d9",
    "bd.rnnn": "ae3f7411e1e6a884f839a4a145c394408398f09854dbc1216ee02faafc98a17b",
    "lq.rnnn": "1957528b752799fddf06270bc5469af7cf54c3badc358544ae2abed730943ff9",
    "mp.rnnn": "4e84a448a4baf937992aaf4d10c8258007ec5d24219b6647dfd5fb4b563ad231",
    "sh.rnnn": "70bb6685eb0c2a1d18e2918dca3fbfbd39317010b1802eb1b6ea73a92f3fdec0",
}


def _validate_arnndn_file_integrity(model_path, model_name):
    """Verifies that an existing RNNoise model file matches its known SHA-256 digest.

    If the file is corrupt or incomplete, it is deleted so a fresh copy can be downloaded.
    """
    expected_hash = ARNNDN_MODEL_SHA256.get(model_name)
    if not expected_hash:
        return True

    try:
        data = model_path.read_bytes()
        if len(data) < 100 or hashlib.sha256(data).hexdigest() != expected_hash:
            log_msg(f"  [Warning] Corrupt ARNNDN model '{model_name}' detected. Deleting to re-download...", is_error=True)
            model_path.unlink()
            return False
        return True
    except Exception as exc:
        log_msg(f"  [Warning] Failed to verify ARNNDN model '{model_name}': {exc}", is_error=True)
        return False


def _store_model_file(directory, model_name):
    """The resolved model file inside directory, or None when absent or when its real path leaves it.

    A file that is a link to somewhere outside the store folder is skipped, so a link placed
    in the store can never hand FFmpeg a file outside it.
    """
    model_file = directory / model_name
    if not model_file.is_file():
        return None
    resolved = model_file.resolve()
    return resolved if resolved.parent == directory.resolve() else None


def _search_model_in_dirs(model_name, search_dirs):
    """Searches the store folders for an RNNoise model file confined to them and verifies its integrity."""
    for directory in search_dirs:
        model_file = _store_model_file(directory, model_name)
        if model_file is not None and _validate_arnndn_file_integrity(model_file, model_name):
            return model_file
    return None


def _get_remote_model_url_path(model_name):
    """Resolves repository relative path for a known or specified model filename."""
    subpath = ARNNDN_MODEL_SUBDIR_MAP.get(model_name, model_name)
    quoted = urllib.parse.quote(subpath)
    return f"{ARNNDN_REMOTE_PATH_PREFIX}/{quoted}"


def _get_pinned_arnndn_digest(model_name):
    """Returns the pinned digest for a supported ARNNDN model."""
    expected_hash = ARNNDN_MODEL_SHA256.get(model_name)
    if expected_hash is None:
        raise ValueError(f"ARNNDN model '{model_name}' has no pinned SHA-256 digest.")
    return expected_hash


def _fetch_remote_model_bytes(model_name):
    """Fetches raw bytes for a designated model over HTTPS."""
    expected_hash = _get_pinned_arnndn_digest(model_name)
    conn = http.client.HTTPSConnection(ARNNDN_REMOTE_HOST, timeout=30)
    try:
        conn.request("GET", _get_remote_model_url_path(model_name), headers={"User-Agent": f"AI-Hybrid-VHS-Audio-Restorer/{__version__}"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP response error {resp.status}: {resp.reason}")
        data = resp.read()
        if len(data) < 100:
            raise ValueError(f"Downloaded model content for {model_name} is too small or invalid.")
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Downloaded model content for {model_name} failed SHA-256 verification.")
        return data
    finally:
        conn.close()


def _download_arnndn_model(model_name, target_path):
    """Downloads an RNNoise (.rnnn) model file automatically from remote repository."""
    log_msg(f"  [System] ARNNDN model '{model_name}' not found locally. Downloading...")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target_path.with_suffix(f"{target_path.suffix}.tmp")

    try:
        data = _fetch_remote_model_bytes(model_name)
        with open(temp_target, "wb") as f:
            f.write(data)
        if target_path.exists():
            target_path.unlink()
        temp_target.rename(target_path)
        log_msg(f"  [System] Successfully downloaded ARNNDN model: {target_path.name}")
        return target_path.resolve()
    except Exception as exc:
        if temp_target.exists():
            temp_target.unlink()
        log_msg(f"  [Warning] Failed to auto-download ARNNDN model '{model_name}': {exc}", is_error=True)
        return None


def _is_direct_rnnn_name(model_name):
    """Validates if target is a simple .rnnn filename without directories."""
    return model_name.endswith(".rnnn") and "/" not in model_name and "\\" not in model_name


def _try_auto_download_arnndn(model_name):
    """Attempts auto-downloading an .rnnn model if the model name is a plain filename."""
    if not _is_direct_rnnn_name(model_name) or model_name not in ARNNDN_MODEL_SHA256:
        return None
    default_target = MODELS_DIR / "arnndn" / model_name
    downloaded = _download_arnndn_model(model_name, default_target)
    if downloaded and downloaded.is_file():
        return downloaded
    return None


def _arnndn_store_dirs():
    """The RNNoise store folders: the package-anchored model store, never the working directory."""
    return [MODELS_DIR / "arnndn", MODELS_DIR]


def _resolve_arnndn_model_path(model_name=ARNNDN_MODEL):
    """Resolves an RNNoise model inside the model store, auto-downloading known names.

    Only the bare filename is honoured, so a planted config.yaml cannot name a path
    outside the store (a CWD-relative or absolute `arnndn_model`): the name is joined onto
    the package-anchored store folders and never opened as given. A `models/` folder in the
    working directory is not searched (a folder of tapes would otherwise supply its own
    store), and a store file whose real path leaves its folder is skipped. Returns None
    when the store has no such model. modules.config also reduces `arnndn_model` to a bare
    `.rnnn` filename before it reaches here.
    """
    safe_name = Path(str(model_name)).name
    found = _search_model_in_dirs(safe_name, _arnndn_store_dirs())
    if found is not None:
        return found
    return _try_auto_download_arnndn(safe_name)
