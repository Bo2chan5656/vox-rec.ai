from __future__ import annotations

import pytest


@pytest.fixture
def audio_bytes(populated, paths):
    s = populated()
    # a work/audio16k.wav, as the preprocess step would leave it
    work = paths.work_dir(s.id)
    work.mkdir(parents=True, exist_ok=True)
    data = bytes(range(256)) * 40  # 10240 bytes, not a real wav: only bytes matter here
    (work / "audio16k.wav").write_bytes(data)
    return s, data


def test_audio_full_and_headers(client, audio_bytes):
    s, data = audio_bytes
    r = client.get(f"/api/sessions/{s.id}/audio")
    assert r.status_code == 200
    assert r.content == data
    assert r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-type"].startswith("audio/")


@pytest.mark.parametrize(
    ("header", "start", "end"),
    [
        ("bytes=0-99", 0, 99),
        ("bytes=1000-1999", 1000, 1999),
        ("bytes=10000-", 10000, 10239),
        ("bytes=-16", 10224, 10239),
    ],
)
def test_audio_range_206_exact_bytes(client, audio_bytes, header, start, end):
    s, data = audio_bytes
    r = client.get(f"/api/sessions/{s.id}/audio", headers={"Range": header})
    assert r.status_code == 206
    assert r.content == data[start : end + 1]
    assert r.headers["content-range"] == f"bytes {start}-{end}/{len(data)}"
    assert r.headers["content-length"] == str(end - start + 1)


def test_audio_range_416(client, audio_bytes):
    s, data = audio_bytes
    r = client.get(f"/api/sessions/{s.id}/audio", headers={"Range": f"bytes={len(data) + 10}-"})
    assert r.status_code == 416
    assert r.headers["content-range"] == f"bytes */{len(data)}"


def test_audio_falls_back_to_source_file(client, populated, paths, repo):
    s = populated()
    assert not (paths.work_dir(s.id) / "audio16k.wav").exists()
    src = paths.abs(repo.list_source_files(s.id)[0].path)
    r = client.get(f"/api/sessions/{s.id}/audio", headers={"Range": "bytes=0-3"})
    assert r.status_code == 206 and r.content == src.read_bytes()[:4] == b"RIFF"


def test_audio_missing_is_404(client, populated, paths, repo):
    s = populated()
    paths.abs(repo.list_source_files(s.id)[0].path).unlink()
    assert client.get(f"/api/sessions/{s.id}/audio").status_code == 404
    assert client.get("/api/sessions/nonexistent/audio").status_code == 404
