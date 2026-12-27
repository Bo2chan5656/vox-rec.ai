"""Trimming and memo over the web API, and the page context for them (design §22, §23)."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
import soundfile as sf

from voicevault.summarize.memo import MAX_MEMO_CHARS, memo_hash
from voicevault.web.render import session_dict, session_summary_dict, trim_label

BAD_TRIMS = "トリミングの指定が正しくありません。画面を読み込み直してください。"


@pytest.fixture(autouse=True)
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


@pytest.fixture
def wav(tmp_path, make_wav):
    return make_wav(tmp_path / "in.wav", 6.0).read_bytes()


def uploads(paths):
    d = paths.run / "uploads"
    return list(d.iterdir()) if d.exists() else []


def post(client, files, trims=None, **data):
    if trims is not None:
        data["trims"] = trims if isinstance(trims, str) else json.dumps(trims)
    return client.post("/api/upload", files=[("files", (n, b, "audio/wav")) for n, b in files], data=data)


# --- preview -------------------------------------------------------------------------------------


def test_preview(client, repo, paths, wav):
    r = client.post("/api/upload/preview", files={"file": ("会議.wav", wav)})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"duration_ms", "peaks"}
    assert d["duration_ms"] == 6000 and len(d["peaks"]) == 2000
    assert max(d["peaks"]) == pytest.approx(0.25, abs=0.01) and min(d["peaks"]) >= 0
    assert repo.list_sessions() == [] and uploads(paths) == []


def test_preview_errors(client, paths, wav):
    r = client.post("/api/upload/preview", files={"file": ("メモ#1.txt", b"hello")})
    assert r.status_code == 400 and r.json()["detail"] == "メモ#1.txt: 音声として読み込めません。"
    assert uploads(paths) == []
    for bad in ({"files": ("a.wav", wav)}, [("file", ("a.wav", wav)), ("file", ("b.wav", wav))]):
        r = client.post("/api/upload/preview", files=bad)
        assert r.status_code == 400 and r.json()["detail"] == "ファイルを1つ選択してください。"


def test_preview_closed_while_sending_is_not_an_error(app, paths):
    """Closing the trim editor aborts the request; that must not end in a traceback in the server's log."""
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/api/upload/preview",
        "raw_path": b"/api/upload/preview", "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8765),
        "headers": [
            (b"host", b"127.0.0.1:8765"),
            (b"x-voicevault", b"1"),
            (b"content-type", b"multipart/form-data; boundary=x"),
        ],
    }  # fmt: skip
    start = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nRIFF'
    incoming = iter([{"type": "http.request", "body": start, "more_body": True}, {"type": "http.disconnect"}])
    sent = []

    async def receive():
        return next(incoming)

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 499 and uploads(paths) == []


def test_preview_decodes_outside_the_event_loop(client, wav, monkeypatch):
    seen = []

    def fake(path, **_):
        seen.append(threading.current_thread().name)
        return 1000, [0.123456]

    monkeypatch.setattr("voicevault.ingest.trim.waveform", fake)
    r = client.post("/api/upload/preview", files={"file": ("a.wav", wav)})
    assert r.json() == {"duration_ms": 1000, "peaks": [0.1235]}
    assert "AnyIO worker" in seen[0]


# --- upload with trims ---------------------------------------------------------------------------


def test_upload_with_trims(client, repo, paths, wav, tmp_path, make_wav):
    other = make_wav(tmp_path / "b.wav", 3.0).read_bytes()
    trims = [{"index": 1, "start_ms": 1000, "end_ms": 4000}]
    r = post(client, [("b.wav", other), ("a.wav", wav)], trims)
    assert r.status_code == 200, r.text
    a, b = (repo.get_session(s) for s in r.json()["sessions"])
    assert "trims" not in a.meta and a.duration_ms == 3000
    assert b.duration_ms == 3000 and b.meta["original_name"] == "a.wav"
    (src,) = repo.list_source_files(b.id)
    assert sf.info(str(paths.abs(src.path))).frames == 144_000
    assert uploads(paths) == [] and not [p for p in paths.run.iterdir() if p.name.startswith("trim")]
    r = post(client, [("a.wav", wav)], [{"index": 0, "start_ms": 1000, "end_ms": 4000}])
    assert r.json() == {"sessions": [], "errors": [], "skipped": 1, "notices": [], "joined": 0}


@pytest.mark.parametrize("trims", ["", "[]"])
def test_upload_without_ranges(client, repo, wav, trims):
    r = post(client, [("a.wav", wav)], trims)
    assert r.status_code == 200 and "trims" not in repo.get_session(r.json()["sessions"][0]).meta


@pytest.mark.parametrize(
    "trims",
    [
        "{",
        "null",
        "{}",
        "[1]",
        "[" * 100_000,
        [{"index": 0, "start_ms": 0}],
        [{"index": 0, "start_ms": 0, "end_ms": 2000, "x": 1}],
        [{"index": 1, "start_ms": 0, "end_ms": 2000}],
        [{"index": -1, "start_ms": 0, "end_ms": 2000}],
        [{"index": True, "start_ms": 0, "end_ms": 2000}],
        [{"index": 0, "start_ms": "0", "end_ms": 2000}],
        [{"index": 0, "start_ms": 0.5, "end_ms": 2000}],
        [{"index": 0, "start_ms": 0, "end_ms": None}],
        [{"index": 0, "start_ms": 0, "end_ms": 2000}, {"index": 0, "start_ms": 3000, "end_ms": 5000}],
    ],
)
def test_malformed_trims_are_400_before_anything_is_written(client, repo, paths, wav, trims):
    r = post(client, [("a.wav", wav)], trims)
    assert r.status_code == 400 and r.json()["detail"] == BAD_TRIMS
    assert repo.list_sessions() == [] and not (paths.run / "uploads").exists()


@pytest.mark.parametrize(
    "start,end,message",
    [(-5, 3000, "開始位置が正しくありません"), (3000, 3000, "開始位置より後"), (0, 0, "開始位置より後"),
     (3000, 3500, "1 秒以上")],
)  # fmt: skip
def test_impossible_ranges_name_the_picked_file(client, paths, wav, start, end, message):
    r = post(client, [("会議#1.wav", wav)], [{"index": 0, "start_ms": start, "end_ms": end}])
    assert r.status_code == 400
    assert r.json()["detail"].startswith("会議#1.wav: ") and message in r.json()["detail"]
    assert not (paths.run / "uploads").exists()


def test_range_beyond_the_file(client, repo, paths, wav, tmp_path, make_wav):
    trims = [{"index": 0, "start_ms": 9000, "end_ms": 20_000}]
    expected = "会議#1.wav: トリミングの開始位置が音声の長さ（00:00:06）を超えています。"
    r = post(client, [("会議#1.wav", wav)], trims)
    assert r.status_code == 400 and r.json()["detail"] == expected
    r = post(client, [("会議#1.wav", wav), ("b.wav", make_wav(tmp_path / "b.wav", 2.0).read_bytes())], trims)
    assert r.status_code == 200 and r.json()["errors"] == [expected] and len(r.json()["sessions"]) == 1
    assert uploads(paths) == []


def test_join_with_trims(client, repo, wav, tmp_path, make_wav):
    other = make_wav(tmp_path / "b.wav", 3.0).read_bytes()
    files = [("REC_20261126_130006.wav", other), ("REC_20261126_130000.wav", wav)]
    r = post(client, files, [{"index": 1, "start_ms": 0, "end_ms": 4000}], join="1")
    assert r.status_code == 200 and r.json()["joined"] == 2, r.text
    s = repo.get_session(r.json()["sessions"][0])
    assert s.gaps == [{"start_ms": 4000, "end_ms": 6000}] and s.duration_ms == 9000
    r = post(client, files, [{"index": 1, "start_ms": 7000, "end_ms": 9000}], join="1")
    assert r.status_code == 400 and "ほかのファイルも取り込んでいません" in r.json()["detail"]


# --- memo ----------------------------------------------------------------------------------------


def test_upload_with_memo(client, repo, wav, tmp_path, make_wav):
    files = [("a.wav", wav), ("b.wav", make_wav(tmp_path / "b.wav", 2.0).read_bytes())]
    r = post(client, files, memo=" 議題\r\n予算 ")
    assert [repo.get_session(s).memo for s in r.json()["sessions"]] == ["議題\n予算"] * 2


@pytest.mark.parametrize("length", [MAX_MEMO_CHARS + 1, 800_000])
def test_upload_with_a_too_long_memo(client, repo, paths, wav, length):
    r = post(client, [("a.wav", wav)], memo="あ" * length)
    assert r.status_code == 400 and "文字以内" in r.json()["detail"]
    assert repo.list_sessions() == [] and not (paths.run / "uploads").exists()


def test_patch_memo_and_stale_flag(client, repo, populated):
    sid = populated().id
    assert client.get(f"/api/sessions/{sid}").json()["memo_stale"] is False
    d = client.patch(f"/api/sessions/{sid}", json={"memo": " 議題：予算 "}).json()
    assert set(d) == {"session", "memo_stale"}
    assert d["session"]["memo"] == "議題：予算" and d["memo_stale"] is True
    d = client.get(f"/api/sessions/{sid}").json()
    assert d["session"]["memo"] == "議題：予算" and d["memo_stale"] is True
    repo.add_summary(sid, template="general", model="fake", markdown="x", memo_hash=memo_hash("議題：予算"))
    assert client.patch(f"/api/sessions/{sid}", json={"title": "別"}).json()["memo_stale"] is False
    assert client.patch(f"/api/sessions/{sid}", json={"memo": None}).json()["memo_stale"] is True
    assert repo.get_session(sid).memo is None and repo.get_session(sid).title == "別"
    r = client.patch(f"/api/sessions/{sid}", json={"memo": "あ" * (MAX_MEMO_CHARS + 1), "title": "変えない"})
    assert r.status_code == 400 and "文字以内" in r.json()["detail"]
    assert repo.get_session(sid).title == "別"


def test_memo_is_never_stale_without_a_summary(client, repo, paths, make_session):
    sid = make_session(repo, paths).id
    assert client.patch(f"/api/sessions/{sid}", json={"memo": "x"}).json()["memo_stale"] is False


def test_memo_is_not_in_the_list(repo, paths, make_session):
    s = repo.update_session(make_session(repo, paths).id, memo="x")
    assert session_dict(s)["memo"] == "x" and "memo" not in session_summary_dict(s)


# --- pages ---------------------------------------------------------------------------------------


def test_page_context(client, repo, cfg, populated):
    c = client.get("/").context
    assert (c["memo_max_store"], c["memo_max_summary"]) == (MAX_MEMO_CHARS, cfg.summary.memo_max_chars)
    s = populated()
    c = client.get(f"/sessions/{s.id}").context
    assert (c["memo_max_store"], c["memo_max_summary"]) == (MAX_MEMO_CHARS, cfg.summary.memo_max_chars)
    assert c["memo_stale"] is False and c["trim_label"] is None
    repo.update_session(s.id, memo="メモ")
    c = client.get(f"/sessions/{s.id}").context
    assert c["memo_stale"] is True and c["session"]["memo"] == "メモ"


T = {"name": "a.wav", "start_ms": 12_000, "end_ms": 2_096_000, "original_ms": 2_700_000, "original_sha256": "0"}


@pytest.mark.parametrize(
    "meta,label",
    [
        ({"trims": [T]}, "トリミング 0:12〜34:56（元は 45:00）"),
        ({"trims": [{**T, "original_ms": None}]}, "トリミング 0:12〜34:56"),
        ({"trims": [T, T, T]}, "3 ファイルをトリミング"),
        ({"trims": [T], "joined": 2}, "1 ファイルをトリミング"),
        ({"trims": [T, "x"]}, "トリミング 0:12〜34:56（元は 45:00）"),
        ({}, None),
        (None, None),
        ([], None),
        ({"trims": None}, None),
        ({"trims": "abc"}, None),
        ({"trims": [{}]}, None),
        ({"trims": [{"start_ms": "1", "end_ms": 2}]}, None),
    ],
)
def test_trim_label(meta, label):
    assert trim_label(meta) == label
