"""`scripts/download_extra_denoisers.py` with the network mocked: pins, archives, refusals and the READMEs."""

import hashlib
import io
import tarfile
import urllib.error
import urllib.request
import zipfile

import pytest

from scripts import download_extra_denoisers as dl


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, pages):
    """The HTTPS opener answers from `pages` (url -> bytes) and records each URL."""
    asked = []

    class _Opener:
        def open(self, request):
            asked.append(request.full_url)
            return _Response(pages[request.full_url])

    monkeypatch.setattr(dl, "https_opener", _Opener)
    return asked


def test_https_opener_has_no_handler_for_other_schemes():
    """Only HTTPS opens: a file:, data: or plain http: URL, or a redirect to one, has no handler."""
    opener = dl.https_opener()
    assert any(isinstance(h, urllib.request.HTTPSHandler) for h in opener.handlers)
    for url in ("file:///etc/passwd", "data:,x", "http://github.com/x"):
        with pytest.raises(urllib.error.URLError):
            opener.open(url)


def test_https_opener_honours_the_https_proxy_only(monkeypatch):
    """HTTPS_PROXY reaches the opener; an http: proxy or redirect still has no handler."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    opener = dl.https_opener()
    by_type = {type(handler): handler for handler in opener.handlers}
    assert by_type[urllib.request.ProxyHandler].proxies == {"https": "http://proxy.invalid:3128"}
    redirect = by_type[urllib.request.HTTPRedirectHandler]
    request = urllib.request.Request("https://github.com/x")
    new = redirect.redirect_request(request, io.BytesIO(), 302, "Found", {}, "http://github.com/y")
    with pytest.raises(urllib.error.URLError):
        opener.open(new)


def test_pinned_https_needs_scheme_host_and_pin():
    assert dl.pinned_https(dl.DFN_URL)
    assert not dl.pinned_https(dl.DFN_URL.replace("https://", "http://"))
    assert not dl.pinned_https("https://example.com/DeepFilterNet3_onnx.tar.gz")


def _tar(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        directory = tarfile.TarInfo("export")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        for name, data in members.items():
            info = tarfile.TarInfo(f"export/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _zip(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("checkpoint/", b"")
        for name, data in members.items():
            archive.writestr(f"checkpoint/{name}", data)
    return buffer.getvalue()


def test_sha256_file_of_absent_and_present(tmp_path):
    assert dl.sha256_file(tmp_path / "none") == ""
    (tmp_path / "a").write_bytes(b"abc")
    assert dl.sha256_file(tmp_path / "a") == _sha(b"abc")


def test_fetch_refuses_an_unpinned_url(monkeypatch):
    asked = _serve(monkeypatch, {})
    with pytest.raises(SystemExit, match="not one of the pinned URLs"):
        dl.fetch("https://example.com/x", "0")
    assert not asked


def test_fetch_refuses_a_non_https_url(monkeypatch):
    plain = dl.DFN_URL.replace("https://", "http://")
    monkeypatch.setattr(dl, "PINNED_URLS", frozenset((plain,)))
    asked = _serve(monkeypatch, {plain: b"x"})
    with pytest.raises(SystemExit, match="not one of the pinned URLs"):
        dl.fetch(plain, _sha(b"x"))
    assert not asked


def test_fetch_checks_the_hash(monkeypatch):
    _serve(monkeypatch, {dl.DFN_URL: b"data"})
    assert dl.fetch(dl.DFN_URL, _sha(b"data")) == b"data"
    with pytest.raises(SystemExit, match="refusing to keep it"):
        dl.fetch(dl.DFN_URL, _sha(b"other"))


def test_write_pinned_refuses_a_moved_member(tmp_path):
    with pytest.raises(SystemExit, match="refusing to keep it"):
        dl.write_pinned(tmp_path / "t", {"a": b"x"}, {"a": _sha(b"y")})


def test_provision_dfn_fetches_then_reuses(monkeypatch, tmp_path):
    members = {name: name.encode() for name in dl.DFN_FILES}
    archive = _tar(members)
    monkeypatch.setattr(dl, "DFN_FILES", {name: _sha(data) for name, data in members.items()})
    monkeypatch.setattr(dl, "DFN_ARCHIVE_SHA256", _sha(archive))
    asked = _serve(monkeypatch, {dl.DFN_URL: archive})
    target = tmp_path / "dfn"
    dl.provision_dfn(target)
    dl.provision_dfn(target)
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert (asked, (target / "enc.onnx").read_bytes(), _sha(b"enc.onnx") in readme) == ([dl.DFN_URL], b"enc.onnx", True)


def test_provision_historical_fetches_archive_and_unet(monkeypatch, tmp_path):
    members = {name: name.encode() for name in dl.HIST_FILES if name != "unet.py"}
    archive = _zip(members)
    pins = {name: _sha(data) for name, data in members.items()}
    pins["unet.py"] = _sha(b"net")
    monkeypatch.setattr(dl, "HIST_FILES", pins)
    monkeypatch.setattr(dl, "HIST_ARCHIVE_SHA256", _sha(archive))
    asked = _serve(monkeypatch, {dl.HIST_URL: archive, dl.HIST_UNET_URL: b"net"})
    target = tmp_path / "hist"
    dl.provision_historical(target)
    written = ((target / "unet.py").read_bytes(), (target / "checkpoint.index").read_bytes())
    assert (asked, written) == ([dl.HIST_URL, dl.HIST_UNET_URL], (b"net", b"checkpoint.index"))


def test_main_provisions_both(monkeypatch):
    called = []
    monkeypatch.setattr(dl, "provision_dfn", lambda: called.append("dfn"))
    monkeypatch.setattr(dl, "provision_historical", lambda: called.append("hist"))
    dl.main()
    assert called == ["dfn", "hist"]
