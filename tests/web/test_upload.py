from __future__ import annotations

from pathlib import Path

import pytest

from voicevault.web.api import safe_filename


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


def test_upload_streams_to_run_uploads_and_imports(client, paths, spawned, monkeypatch):
    seen = {}

    def fake_import(
        cfg, repo, paths_, files, *, title=None, move=False, errors=None, template=None, locations=None, **kw
    ):
        seen["title"], seen["move"], seen["join"] = title, move, kw.get("join")
        seen["names"] = [f.name for f in files]
        seen["dirs"] = {f.parent.parent.parent for f in files}
        seen["data"] = [f.read_bytes() for f in files]
        return [f"20260101-00000{i}-aaaa" for i in range(len(files))]

    monkeypatch.setattr("voicevault.ingest.upload.import_files", fake_import)
    big = b"\x00\x01" * (1024 * 1024 + 5)  # larger than one read chunk
    r = client.post(
        "/api/upload",
        files=[("files", ("会議.wav", big, "audio/wav")), ("files", ("b.m4a", b"abc", "audio/mp4"))],
        data={"title": "  朝会  "},
    )
    assert r.status_code == 200, r.text
    assert r.json() == {
        "sessions": ["20260101-000000-aaaa", "20260101-000001-aaaa"],
        "errors": [],
        "skipped": 0,
        "notices": [],
        "joined": 0,
    }
    assert seen["move"] is True and seen["title"] == "朝会" and seen["join"] is False
    assert seen["dirs"] == {paths.run / "uploads"}
    assert seen["names"] == ["会議.wav", "b.m4a"]  # the user's names (one sub-directory per file)
    assert seen["data"] == [big, b"abc"]
    assert len(spawned) == 1
    # temp upload dir is cleaned up afterwards
    assert list((paths.run / "uploads").iterdir()) == []


def test_upload_without_files_is_400(client, spawned):
    r = client.post("/api/upload", data={"title": "x"})
    assert r.status_code == 400
    assert spawned == []


def test_upload_import_error_and_501(client, spawned, monkeypatch):
    def bad(*a, **k):
        raise ValueError("対応していない形式です")

    monkeypatch.setattr("voicevault.ingest.upload.import_files", bad)
    r = client.post("/api/upload", files={"files": ("x.txt", b"hello")})
    assert r.status_code == 400 and "形式" in r.json()["detail"]

    def ni(*a, **k):
        raise NotImplementedError

    monkeypatch.setattr("voicevault.ingest.upload.import_files", ni)
    assert client.post("/api/upload", files={"files": ("x.wav", b"hello")}).status_code == 501
    assert spawned == []


def test_safe_filename_never_contains_directories():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\temp\\a b.wav") == "a b.wav"
    assert safe_filename("") == "upload" and safe_filename(None) == "upload"
    assert safe_filename(".hidden") == "hidden"
    assert "/" not in safe_filename("a/b\x00c.wav")
    assert len(safe_filename("x" * 400 + ".wav")) <= 150
    assert Path(safe_filename("録音 1.m4a")).suffix == ".m4a"


def test_upload_hostile_filename(client, paths, spawned, monkeypatch):
    got = {}

    def fake_import(
        cfg, repo, paths_, files, *, title=None, move=False, errors=None, template=None, locations=None, **kw
    ):
        got["files"] = files
        return ["20260101-000000-aaaa"]

    monkeypatch.setattr("voicevault.ingest.upload.import_files", fake_import)
    r = client.post("/api/upload", files={"files": ("../../../evil.wav", b"x")})
    assert r.status_code == 200
    (f,) = got["files"]
    assert f.parents[2] == paths.run / "uploads" and f.name == "evil.wav"


def test_upload_reports_unreadable_files_per_file(client, paths, cfg, spawned, make_wav, tmp_path):
    """Real import_files: one good WAV + one non-audio file -> 200 with a per-file error, not a 400."""
    wav = make_wav(tmp_path / "good.wav", 3.0, kind="speechlike")
    r = client.post(
        "/api/upload",
        files=[("files", ("good.wav", wav.read_bytes(), "audio/wav")), ("files", ("memo.txt", b"hello", "text/plain"))],
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["sessions"]) == 1 and d["skipped"] == 0
    assert len(d["errors"]) == 1 and d["errors"][0].startswith("memo.txt:")
    assert len(spawned) == 1
    # Uploading the same WAV again: a duplicate, not an error.
    r = client.post("/api/upload", files=[("files", ("good.wav", wav.read_bytes(), "audio/wav"))])
    assert r.status_code == 200
    assert r.json() == {"sessions": [], "errors": [], "skipped": 1, "notices": [], "joined": 0}
    assert len(spawned) == 1
    # Only unreadable files -> 400 with the message.
    r = client.post("/api/upload", files=[("files", ("memo.txt", b"hello", "text/plain"))])
    assert r.status_code == 400 and "memo.txt" in r.json()["detail"]


def _wav_files(make_wav, tmp_path):
    wav = make_wav(tmp_path / "good.wav", 3.0, kind="speechlike")
    return [("files", ("good.wav", wav.read_bytes(), "audio/wav"))]


def test_upload_passes_template_and_location(client, spawned, monkeypatch):
    seen = {}

    def fake_import(
        cfg, repo, paths_, files, *, title=None, move=False, errors=None, template=None, locations=None, **kw
    ):
        seen["template"], seen["locations"] = template, locations
        return ["20260101-000000-aaaa"]

    monkeypatch.setattr("voicevault.ingest.upload.import_files", fake_import)
    r = client.post(
        "/api/upload", files={"files": ("a.wav", b"x")}, data={"template": " meeting ", "location": "colab-text"}
    )
    assert r.status_code == 200, r.text
    assert seen == {
        "template": "meeting",
        "locations": {"transcribe": "local", "diarize": "local", "summarize": "colab"},
    }
    r = client.post("/api/upload", files={"files": ("a.wav", b"x")}, data={"template": "", "location": "default"})
    assert r.status_code == 200
    assert seen == {"template": None, "locations": {}}


def test_upload_template_and_location_end_to_end(client, repo, cfg, spawned, make_wav, tmp_path):
    r = client.post(
        "/api/upload", files=_wav_files(make_wav, tmp_path), data={"template": "meeting", "location": "colab"}
    )
    assert r.status_code == 200, r.text
    (sid,) = r.json()["sessions"]
    s = repo.get_session(sid)
    assert s.template == "meeting"
    assert s.locations == {"transcribe": "colab", "diarize": "colab", "summarize": "colab"}
    assert repo.list_jobs(sid) and len(spawned) == 1


def test_upload_colab_text_end_to_end(client, repo, spawned, make_wav, tmp_path):
    r = client.post("/api/upload", files=_wav_files(make_wav, tmp_path), data={"location": "colab-text"})
    (sid,) = r.json()["sessions"]
    assert repo.get_session(sid).locations == {"transcribe": "local", "diarize": "local", "summarize": "colab"}


def test_upload_without_fields_keeps_defaults(client, repo, cfg, spawned, make_wav, tmp_path):
    r = client.post("/api/upload", files=_wav_files(make_wav, tmp_path))
    (sid,) = r.json()["sessions"]
    s = repo.get_session(sid)
    assert s.template == cfg.summary.default_template and not s.locations


def test_upload_unknown_template_is_400_and_imports_nothing(client, repo, paths, spawned, make_wav, tmp_path):
    r = client.post("/api/upload", files=_wav_files(make_wav, tmp_path), data={"template": "nope"})
    assert r.status_code == 400 and "nope" in r.json()["detail"]
    assert repo.list_sessions() == [] and spawned == []
    assert not (paths.run / "uploads").exists() or list((paths.run / "uploads").iterdir()) == []


@pytest.mark.parametrize("location", ["remote", "Colab", "custom"])
def test_upload_bad_location_is_400_and_imports_nothing(client, repo, paths, spawned, make_wav, tmp_path, location):
    r = client.post("/api/upload", files=_wav_files(make_wav, tmp_path), data={"location": location})
    assert r.status_code == 400 and r.json()["detail"] == "処理場所の指定が正しくありません。"
    assert repo.list_sessions() == [] and spawned == []
    assert not (paths.run / "uploads").exists() or list((paths.run / "uploads").iterdir()) == []


def test_upload_validates_before_writing_files(client, paths, spawned):
    r = client.post("/api/upload", files={"files": ("a.wav", b"x")}, data={"location": "bogus"})
    assert r.status_code == 400
    assert not (paths.run / "uploads").exists()


# --- join ---------------------------------------------------------------------------------------------

A = "TX01_MIC001_20261126_130000_orig.wav"
B = "TX01_MIC002_20261126_130002_orig.wav"


def _parts(make_wav, tmp_path, first_seconds=2.0):
    a = make_wav(tmp_path / "src" / "a.wav", first_seconds)
    b = make_wav(tmp_path / "src" / "b.wav", 2.5)
    return [("files", (B, b.read_bytes(), "audio/wav")), ("files", (A, a.read_bytes(), "audio/wav"))]


@pytest.mark.parametrize("flag", ["1", "true", "ON"])
def test_upload_join_makes_one_session(client, repo, spawned, make_wav, tmp_path, flag):
    r = client.post("/api/upload", files=_parts(make_wav, tmp_path), data={"join": flag})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["sessions"]) == 1 and d["joined"] == 2 and d["skipped"] == 0
    assert d["notices"] == [] and d["errors"] == []
    srcs = repo.list_source_files(d["sessions"][0])
    assert [Path(x.original_path).name for x in srcs] == [A, B]
    assert repo.get_session(d["sessions"][0]).meta["original_names"] == [A, B]
    assert len(spawned) == 1
    # the same files joined again -> nothing new
    r = client.post("/api/upload", files=_parts(make_wav, tmp_path), data={"join": flag})
    assert r.json() == {"sessions": [], "errors": [], "skipped": 2, "notices": [], "joined": 0}


@pytest.mark.parametrize("data", [{}, {"join": "0"}, {"join": "no"}])
def test_upload_without_join_keeps_one_session_per_file(client, spawned, make_wav, tmp_path, data):
    r = client.post("/api/upload", files=_parts(make_wav, tmp_path), data=data)
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["sessions"]) == 2 and d["joined"] == 0 and d["notices"] == []


def test_upload_join_overlap_is_400_with_user_names(client, repo, paths, spawned, make_wav, tmp_path):
    r = client.post("/api/upload", files=_parts(make_wav, tmp_path, first_seconds=10.0), data={"join": "1"})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "重なっています" in detail and f"「{A}」と「{B}」" in detail
    assert repo.list_sessions() == [] and spawned == []
    assert list((paths.run / "uploads").iterdir()) == []


def test_upload_join_with_unreadable_file_is_400(client, repo, spawned, make_wav, tmp_path):
    files = [*_parts(make_wav, tmp_path), ("files", ("memo.txt", b"hello", "text/plain"))]
    r = client.post("/api/upload", files=files, data={"join": "1"})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail.startswith("memo.txt:") and "ほかのファイルも取り込んでいません" in detail
    assert repo.list_sessions() == []


def test_upload_join_reports_notices(client, repo, spawned, make_wav, tmp_path):
    a = make_wav(tmp_path / "src" / "a.wav", 2.0)
    r = client.post("/api/upload", files=[("files", (A, a.read_bytes(), "audio/wav"))], data={"title": "前半"})
    assert r.status_code == 200
    r = client.post("/api/upload", files=_parts(make_wav, tmp_path), data={"join": "1"})
    d = r.json()
    assert d["joined"] == 2 and len(d["notices"]) == 1
    assert d["notices"][0].startswith(f"「{A}」は取り込み済みの録音「前半」にも含まれています。")


def test_upload_join_of_identical_files_is_not_reported_as_joined(client, repo, spawned, make_wav, tmp_path):
    a = make_wav(tmp_path / "src" / "a.wav", 2.0).read_bytes()
    files = [("files", (A, a, "audio/wav")), ("files", ("copy.wav", a, "audio/wav"))]
    r = client.post("/api/upload", files=files, data={"join": "1"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["sessions"]) == 1 and d["joined"] == 0
    assert len(repo.list_source_files(d["sessions"][0])) == 1
