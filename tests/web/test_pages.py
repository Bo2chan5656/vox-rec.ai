from __future__ import annotations

from voicevault.models import InputType, SessionStatus


def test_index_empty(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "まだ録音がありません" in r.text
    assert 'id="dropzone"' in r.text  # IN-07 drop zone
    assert 'id="recorder"' in r.text  # recorder panel on every page
    assert "content-security-policy" in r.headers


def test_index_lists_sessions(client, repo, paths, make_session):
    a = make_session(repo, paths, title="朝会")
    b = make_session(repo, paths, input_type=InputType.live_auto, title="<i>x</i>")
    repo.update_session(a.id, status=SessionStatus.done, allow_external=True)
    r = client.get("/")
    assert r.status_code == 200
    for label in ("日時", "長さ", "状態", "タイトル", "入力", "外部送信"):
        assert label in r.text
    assert "朝会" in r.text and "完了" in r.text and "取り込み" in r.text
    assert "自動録音" in r.text  # input label of b
    assert "テキストのみ" in r.text and "送信なし" in r.text
    assert f"/sessions/{a.id}" in r.text and f"/sessions/{b.id}" in r.text
    assert "<i>x</i>" not in r.text and "&lt;i&gt;x&lt;/i&gt;" in r.text


def test_detail_rendering(client, populated):
    s = populated()
    r = client.get(f"/sessions/{s.id}")
    assert r.status_code == 200
    html = r.text
    assert "定例ミーティング" in html
    # speaker display names: set name, and 「話者2」 for the unnamed second label
    assert "田中" in html and "話者2" in html
    assert "[00:00:00]" in html and "[00:01:05]" in html
    assert 'data-start="2500"' in html
    # transcript text is escaped
    assert "<b>こんにちは</b>" not in html and "&lt;b&gt;こんにちは&lt;/b&gt;" in html
    # latest summary rendered as markdown, raw HTML escaped
    assert "新要約" in html and "<li>項目A</li>" in html
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    assert "旧要約" not in html
    # version switcher and audio player, edit form pieces
    assert "?v=1" in html and "?v=2" in html
    assert f"/api/sessions/{s.id}/audio" in html
    assert "既定（設定に従う）" in html and "Colab（音声を含む）" in html and "Colab（要約のみ）" in html
    assert "export.md" in html and "切り出す" in html and "話者分離を実行" in html


def test_detail_selects_summary_version(client, populated):
    s = populated()
    r = client.get(f"/sessions/{s.id}?v=1")
    assert "旧要約" in r.text and "新要約" not in r.text
    r = client.get(f"/sessions/{s.id}?v=99")  # unknown version: falls back to the latest
    assert "新要約" in r.text


def test_detail_unknown_session_is_404(client):
    r = client.get("/sessions/20990101-000000-abcd")
    assert r.status_code == 404
    assert "見つかりません" in r.text
    assert client.get("/sessions/..%2f..%2fetc").status_code == 404


def test_static_assets(client):
    for name in ("style.css", "common.js", "index.js", "session.js"):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200, name


def test_location_select_and_scope_badges(client, populated, repo, cfg):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    assert '<option value="default" selected>' in html and "ext-none" in html and "送信なし" in html
    assert "既定では Mac で処理します。この録音で Colab を選ぶと Colab で処理します" in html

    cfg.colab.enabled = True
    repo.update_session(s.id, locations={"transcribe": "colab", "diarize": "colab", "summarize": "colab"})
    html = client.get(f"/sessions/{s.id}").text
    assert '<option value="colab" selected>' in html and "ext-audio" in html and "音声を含む" in html
    assert "文字起こし＝Colab" in html and "既定では Mac で処理します" not in html
    assert "ext-audio" in client.get("/").text

    repo.update_session(s.id, locations={"transcribe": "local", "diarize": "local", "summarize": "colab"})
    html = client.get(f"/sessions/{s.id}").text
    assert '<option value="colab-text" selected>' in html and "テキストのみ" in html and "ext-text" in html


def test_preset_drives_default_and_scope(client, populated, cfg):
    s = populated()
    cfg.colab.enabled = True
    cfg.processing.preset = "colab-text"
    html = client.get(f"/sessions/{s.id}").text
    assert '<option value="default" selected>' in html and "要約＝Colab" in html and "ext-text" in html
    assert client.get(f"/api/sessions/{s.id}").json()["session"]["external_scope"] == "text"


def test_jobs_show_location(client, populated, repo):
    from voicevault.jobs import queue

    s = populated()
    queue.enqueue_session(repo, s.id)
    job = next(j for j in repo.list_jobs(s.id) if j.step == "summarize")
    queue.set_job_location(repo, job.id, "colab")
    jobs = client.get(f"/api/sessions/{s.id}/jobs").json()["jobs"]
    by_step = {j["step"]: j for j in jobs}
    assert by_step["summarize"]["location"] == "colab" and by_step["summarize"]["location_label"] == "Colab"
    assert by_step["preprocess"]["location_label"] == "Mac"
    assert 'class="job-loc' in client.get(f"/sessions/{s.id}").text


def test_action_forms_have_location_selects_with_effective_label(client, populated, cfg, repo):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    for form in ("reprocess-form", "diarize-form", "summarize-form"):
        block = html.split(f'id="{form}"')[1].split("</form>")[0]
        assert '<select name="location">' in block
        assert '<option value="local">Mac</option>' in block and '<option value="colab">Colab</option>' in block
        assert '<option value="">現在の設定（Mac）</option>' in block
    # mixed effective locations: per-step label for 再処理, per-step value for the others
    repo.update_session(s.id, locations={"summarize": "colab"})
    html = client.get(f"/sessions/{s.id}").text
    assert "現在の設定（文字起こし＝Mac／話者分離＝Mac／要約＝Colab）" in html
    assert html.split('id="diarize-form"')[1].split("</form>")[0].count("現在の設定（Mac）") == 1
    assert html.split('id="summarize-form"')[1].split("</form>")[0].count("現在の設定（Colab）") == 1


def test_explicit_colab_shows_badge_even_when_disabled(client, populated, repo, cfg):
    s = populated()
    assert cfg.colab.enabled is False
    repo.update_session(s.id, locations={"transcribe": "colab", "diarize": "colab", "summarize": "colab"})
    html = client.get(f"/sessions/{s.id}").text
    assert "ext-audio" in html and "音声を含む" in html and "文字起こし＝Colab" in html
    d = client.get(f"/api/sessions/{s.id}").json()["session"]
    assert d["external_scope"] == "audio" and d["effective_all_label"] == "Colab"
    assert d["effective_locations"]["summarize"] == "Colab"
