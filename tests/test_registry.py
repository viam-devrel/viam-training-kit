import io
import json
import tarfile

import pytest

from viam_training_kit import registry as vp


def make_pkg(path, files):
    with tarfile.open(path, "w:gz") as tf:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path.as_uri()


def test_parse_ref():
    assert vp.parse_ref("viam:org-1/diff-ik-pick-smolvla@4") == ("org-1", "diff-ik-pick-smolvla", "4")
    for bad in ("viam:org-1/name", "viam:name@4", "viam:/name@4", "viam:org/@4", "viam:org/name@"):
        with pytest.raises(SystemExit):
            vp.parse_ref(bad)


def test_parse_ref_requires_prefix():
    with pytest.raises(SystemExit, match="viam:"):
        vp.parse_ref("org-1/name@4")


def test_empty_url(tmp_path):
    with pytest.raises(SystemExit, match="no download URL"):
        vp.download_package("viam:org/name@4", tmp_path, url_for=lambda *_: ("", {}))


def test_corrupt_archive(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not a gzip")
    with pytest.raises(SystemExit, match="cannot download or unpack"):
        vp.download_package("viam:org/name@4", tmp_path / "dl", url_for=lambda *_: (bad.as_uri(), {}))


def test_sdk_private_attrs():
    client = pytest.importorskip("viam.app.viam_client").ViamClient
    assert {"_channel", "_metadata"} <= set(client.__annotations__)


def test_needs_job_credentials(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_KEY_ID", raising=False)
    with pytest.raises(SystemExit, match="API_KEY"):
        vp.package_url("org", "name", "4")


def test_download_sends_the_auth_header(tmp_path, monkeypatch):
    # Package URLs on app.viam.com return 403 without the bearer token.
    url = make_pkg(tmp_path / "p.tar.gz", {"config.json": "{}"})
    real, sent = vp.urllib.request.urlopen, []

    def spy(req, timeout=None):
        sent.append(dict(req.header_items()))
        return real(req.full_url, timeout=timeout)

    monkeypatch.setattr(vp.urllib.request, "urlopen", spy)
    vp.download_package("viam:org/name@4", tmp_path / "dl",
                          url_for=lambda *_: (url, {"Authorization": "Bearer t"}))
    assert sent == [{"Authorization": "Bearer t"}]


def test_download_package_returns_the_unpacked_folder(tmp_path):
    url = make_pkg(tmp_path / "p.tar.gz", {"labels.parquet": "x"})
    root = vp.download_package("viam:org/labels@1", tmp_path / "d", url_for=lambda *_: (url, {}))
    assert (root / "labels.parquet").exists()
