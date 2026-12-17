"""Static assets: versioned URLs in pages and revalidation headers, so an update never leaves the
browser running an old script (the copy button once did nothing because of a cached session.js)."""

from __future__ import annotations

import os
import re

from voicevault.web import app as app_module

STATIC_REF = re.compile(r'(?:src|href)="(/static/[^"]+)"')


def test_pages_reference_versioned_assets(client):
    for url in ("/", "/templates", "/colab"):
        html = client.get(url).text
        refs = STATIC_REF.findall(html)
        assert refs, url
        assert all(re.fullmatch(r"/static/[\w.-]+\?v=[0-9a-f]+", r) for r in refs), refs


def test_asset_url_changes_when_the_file_changes(tmp_path, monkeypatch):
    (tmp_path / "x.js").write_text("1")
    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    first = app_module.asset_url("x.js")
    st = (tmp_path / "x.js").stat()
    os.utime(tmp_path / "x.js", ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    second = app_module.asset_url("x.js")
    assert first.startswith("/static/x.js?v=") and second != first
    assert app_module.asset_url("missing.js") == "/static/missing.js"


def test_static_files_are_revalidated(client):
    r = client.get("/static/session.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert "summary-copy" in r.text
    etag = r.headers["etag"]
    assert client.get("/static/session.js", headers={"If-None-Match": etag}).status_code == 304
