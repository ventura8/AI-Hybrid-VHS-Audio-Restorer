#!/usr/bin/env python3
"""Fetches the model-switch candidates' weights, checksum-pinned, with their provenance.

- DeepFilterNet3's official ONNX export (github.com/Rikorose/DeepFilterNet,
  `models/DeepFilterNet3_onnx.tar.gz`, MIT or Apache-2.0) into `models/deepfilternet3/`,
  read by `modules/dfn_denoise.py` on the main venv's onnxruntime-gpu.
- The Moliner & Valimaki two-stage U-Net (github.com/eloimoliner/denoising-historical-recordings,
  MIT): release v0.0's `checkpoint.zip` and the model definition `unet.py` at commit 114fce7,
  into `models/historical-denoise/`, read by `tools/historical-denoise/run_denoise.py` in its own
  venv (`poetry --directory tools/historical-denoise install --only main --no-root`).

Fetched 2026-12-02: 8.0 MB in 2 s and 264 MB in 12 s. A file that does not hash to its pin is
refused. The files are not tracked; this script and the READMEs it writes are.
"""

import hashlib
import io
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODELS = Path(__file__).resolve().parent.parent / "models"
DFN_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3_onnx.tar.gz"
DFN_ARCHIVE_SHA256 = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
DFN_FILES = {
    "enc.onnx": "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916",
    "erb_dec.onnx": "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895",
    "df_dec.onnx": "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a",
    "config.ini": "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290",
}
HIST_URL = "https://github.com/eloimoliner/denoising-historical-recordings/releases/download/v0.0/checkpoint.zip"
HIST_ARCHIVE_SHA256 = "964cda73631a60ca09def2640f71b48e97f3e3fee9a6bcaf4827dc1f91030ac9"
HIST_UNET_URL = (
    "https://raw.githubusercontent.com/eloimoliner/denoising-historical-recordings/114fce7c849c5c5ed9c1c69bdb1610a5b949796b/unet.py"
)
UNET_FILE = "unet.py"
HIST_FILES = {
    "checkpoint": "02988027faf3f16b4088ee83c2ade14098e8ffb325c23a576cc639dae48aa936",
    "checkpoint.index": "d582e6b5724cd7faa646b54bf3befe9e759241261118e2ddc22f1704deffc540",
    "checkpoint.data-00000-of-00001": "40385267bb050426ed8a1384f983f19b1de18333fb6143689dd6f3bc5420aeaa",
    UNET_FILE: "91264259eeb18c75d7878c9f66a827ce33fb2ad36d6748d967504ed27e1dcbb4",
}
DFN_README = """# DeepFilterNet3 (official ONNX export): provenance and licensing

`enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` and `config.ini` from
`models/DeepFilterNet3_onnx.tar.gz` of
<https://github.com/Rikorose/DeepFilterNet>, fetched by
`scripts/download_extra_denoisers.py`. License: MIT or Apache-2.0, at your
option. Read by `modules/dfn_denoise.py` (the `deepfilternet3` model
switch).

Reference: H. Schroeter et al., "DeepFilterNet: Perceptually Motivated
Real-Time Speech Enhancement", Interspeech 2023.

SHA-256 as fetched:

"""
HIST_README = """# Two-stage U-Net for historical recordings: provenance and licensing

The checkpoint of release v0.0 (`checkpoint.zip`) and the model definition
`unet.py` at commit 114fce7 of
<https://github.com/eloimoliner/denoising-historical-recordings>, fetched by
`scripts/download_extra_denoisers.py`. License: MIT. Run by
`tools/historical-denoise/run_denoise.py` (the `historical_music` model
switch).

Reference: E. Moliner and V. Valimaki, "A two-stage U-Net for high-fidelity
denoising of historical recordings", ICASSP 2022.

SHA-256 as fetched:

"""


PINNED_URLS = frozenset((DFN_URL, HIST_URL, HIST_UNET_URL))
# The hosts the pinned URLs and GitHub's redirects resolve to (2026-12-08, `curl -sI`:
# `/raw/` 302s to raw.githubusercontent.com, a release asset to
# release-assets.githubusercontent.com; objects.githubusercontent.com is the older asset host).
ALLOWED_HOSTS = frozenset(
    ("github.com", "raw.githubusercontent.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com")
)
# Seconds per socket operation (connect, each read) before a stalled server or proxy fails the fetch.
FETCH_TIMEOUT_S = 60


class AllowedHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an https URL on ALLOWED_HOSTS; any other target raises URLError."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urllib.parse.urlsplit(newurl)
        if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
            raise urllib.error.URLError(f"redirect to {newurl} refused: not https on an allowed host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def https_opener():
    """An opener that speaks HTTPS only: no file:, ftp:, data: or plain http: handler,
    so a URL or redirect to another scheme raises URLError. The environment's HTTPS
    proxy (HTTPS_PROXY, NO_PROXY) is honoured; proxies for other schemes are dropped."""
    proxies = {scheme: url for scheme, url in urllib.request.getproxies().items() if scheme == "https"}
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(proxies),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        AllowedHostRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def pinned_https(url):
    """Whether `url` is one of the pinned URLs, on HTTPS, on an allowed host."""
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "https" and parts.hostname in ALLOWED_HOSTS and url in PINNED_URLS


def sha256_bytes(data):
    """The SHA-256 of `data`."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    """The file's SHA-256, or "" when it is absent."""
    path = Path(path)
    return sha256_bytes(path.read_bytes()) if path.is_file() else ""


def fetch(url, expected):
    """The bytes at `url`; refused unless they hash to `expected`."""
    if not pinned_https(url):
        raise SystemExit(f"{url}: not one of the pinned URLs; refusing to fetch it")
    with https_opener().open(urllib.request.Request(url), timeout=FETCH_TIMEOUT_S) as response:
        data = response.read()
    actual = sha256_bytes(data)
    if actual != expected:
        raise SystemExit(f"{url}: fetched {actual}, expected {expected}; refusing to keep it")
    return data


def present(target_dir, pins):
    """Whether every pinned file is already in `target_dir` with its hash."""
    return all(sha256_file(Path(target_dir) / name) == digest for name, digest in pins.items())


def write_pinned(target_dir, members, pins):
    """Writes each pinned member (name -> bytes) into `target_dir`, refusing one whose hash moved."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in pins.items():
        data = members[name]
        if sha256_bytes(data) != digest:
            raise SystemExit(f"{name}: hash {sha256_bytes(data)}, expected {digest}; refusing to keep it")
        (target_dir / name).write_bytes(data)


def tar_members(data):
    """The archive's regular files by base name."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        return {Path(m.name).name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}


def zip_members(data):
    """The archive's files by base name."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {Path(name).name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}


def provision_dfn(target_dir=MODELS / "deepfilternet3"):
    """DeepFilterNet3's export into `target_dir`."""
    if not present(target_dir, DFN_FILES):
        write_pinned(target_dir, tar_members(fetch(DFN_URL, DFN_ARCHIVE_SHA256)), DFN_FILES)
    write_readme(target_dir, DFN_README, DFN_FILES)


def provision_historical(target_dir=MODELS / "historical-denoise"):
    """The U-Net's checkpoint and definition into `target_dir`."""
    if not present(target_dir, HIST_FILES):
        members = zip_members(fetch(HIST_URL, HIST_ARCHIVE_SHA256))
        members[UNET_FILE] = fetch(HIST_UNET_URL, HIST_FILES[UNET_FILE])
        write_pinned(target_dir, members, HIST_FILES)
    write_readme(target_dir, HIST_README, HIST_FILES)


def write_readme(target_dir, text, pins):
    """The provenance note with the pinned hashes."""
    lines = text + "".join(f"- `{name}`: `{digest}`\n" for name, digest in pins.items())
    (Path(target_dir) / "README.md").write_text(lines, encoding="utf-8", newline="\n")
    print(f"{target_dir}: ready")


def main():
    """Provisions both candidates."""
    provision_dfn()
    provision_historical()


if __name__ == "__main__":
    main()
