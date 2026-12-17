import subprocess
import sys

import pytest
from typer.testing import CliRunner

from voicevault import __version__
from voicevault.cli import app
from voicevault.config import default_config_path

runner = CliRunner()


def test_help_lists_all_commands():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    for name in [
        "version", "config", "rec", "watch", "ingest", "import", "session", "diarize", "speakers",
        "summarize", "export", "templates", "run-once", "process", "jobs", "doctor", "device",
        "install-agent", "uninstall-agent", "models", "ui",
    ]:  # fmt: skip
        assert name in res.output, name


@pytest.mark.parametrize(
    "args",
    [["rec", "--help"], ["rec", "auto", "--help"], ["session", "cut", "--help"], ["models", "pull", "--help"]],
)
def test_sub_help(args):
    assert runner.invoke(app, args).exit_code == 0


def test_version():
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0 and __version__ in res.output


def test_config_show_path_init(cfg):
    res = runner.invoke(app, ["config", "show"])
    assert res.exit_code == 0
    assert "engine: fake" in res.output and str(cfg.data_dir) in res.output

    res = runner.invoke(app, ["config", "path"])
    assert res.exit_code == 0 and res.output.strip() == str(default_config_path())

    res = runner.invoke(app, ["config", "init"])
    assert res.exit_code == 1  # cfg fixture already wrote the file
    res = runner.invoke(app, ["config", "init", "--force"])
    assert res.exit_code == 0
    assert "自動録音" in default_config_path().read_text()


def _leaf_commands(group, prefix=()):
    for name, cmd in group.commands.items():
        path = (*prefix, name)
        if getattr(cmd, "commands", None):
            yield from _leaf_commands(cmd, path)
        else:
            yield path


def test_no_command_is_a_stub(cfg):
    """Every command is implemented: none prints 「未実装」 or exits 2 (the old stub contract)."""
    import typer.main

    from voicevault.cli import _common

    assert not hasattr(_common, "not_implemented")
    root = typer.main.get_command(app)
    # Commands that are safe to run with no arguments in the test data dir.
    safe = {("session", "list"), ("jobs",), ("templates", "list"), ("version",), ("config", "path")}
    leaves = list(_leaf_commands(root))
    assert len(leaves) > 30
    for path in leaves:
        res = runner.invoke(app, [*path, "--help"])
        assert res.exit_code == 0, path
        if path in safe:
            res = runner.invoke(app, list(path))
            assert res.exit_code != 2, (path, res.output)
            assert "未実装" not in res.output, path


def test_python_dash_m():
    out = subprocess.run([sys.executable, "-m", "voicevault", "version"], capture_output=True, text=True, check=True)
    assert __version__ in out.stdout


def test_config_set_secret(cfg, monkeypatch):
    from voicevault import secrets

    store: dict[str, str] = {}
    monkeypatch.setattr(secrets, "set_secret", lambda name, value: store.__setitem__(name, value))
    monkeypatch.setattr(secrets, "delete_secret", lambda name: store.pop(name, None))
    res = runner.invoke(app, ["config", "set-secret", "hf_token"], input="hf_secret123\n")
    assert res.exit_code == 0, res.output
    assert store == {"hf_token": "hf_secret123"} and "hf_secret123" not in res.output
    res = runner.invoke(app, ["config", "set-secret", "hf_token", "--delete"])
    assert res.exit_code == 0 and store == {}
    assert runner.invoke(app, ["config", "set-secret", "../x"], input="v\n").exit_code == 2


def test_import_template_and_location(cfg, repo, make_wav, tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: spawned.append(a))
    wav = make_wav(tmp_path / "in" / "a.wav", 2.0, kind="speechlike")
    res = runner.invoke(app, ["import", str(wav), "--template", "meeting", "--location", "colab-text"])
    assert res.exit_code == 0, res.output
    (sid,) = [ln.split(": ")[1] for ln in res.output.splitlines() if ln.startswith("取り込みました")]
    s = repo.get_session(sid)
    assert s.template == "meeting"
    assert s.locations == {"transcribe": "local", "diarize": "local", "summarize": "colab"}
    assert repo.list_jobs(sid) and len(spawned) == 1


def test_import_without_template_and_location_uses_defaults(cfg, repo, make_wav, tmp_path, monkeypatch):
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: None)
    wav = make_wav(tmp_path / "in" / "a.wav", 2.0, kind="speechlike")
    res = runner.invoke(app, ["import", str(wav)])
    assert res.exit_code == 0, res.output
    (s,) = repo.list_sessions()
    assert s.template == cfg.summary.default_template and not s.locations


@pytest.mark.parametrize(
    "extra,message",
    [(["--template", "nope"], "見つかりません"), (["--location", "remote"], "--location")],
)
def test_import_rejects_bad_template_or_location(cfg, repo, make_wav, tmp_path, extra, message):
    wav = make_wav(tmp_path / "in" / "a.wav", 2.0, kind="speechlike")
    res = runner.invoke(app, ["import", str(wav), *extra])
    assert res.exit_code == 2
    assert message in res.output  # CliRunner mixes stderr into output
    assert repo.list_sessions() == []


def test_import_join(cfg, repo, make_wav, tmp_path, monkeypatch):
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: None)
    a = make_wav(tmp_path / "in" / "TX01_MIC001_20261126_130000_orig.wav", 2.0)
    b = make_wav(tmp_path / "in" / "TX01_MIC002_20261126_130002_orig.wav", 2.5)
    res = runner.invoke(app, ["import", "--join", str(b), str(a)])
    assert res.exit_code == 0, res.output
    assert "取り込み: 1 セッション（2 ファイルを1つにまとめました）" in res.output
    (s,) = repo.list_sessions()
    assert s.meta["joined"] == 2 and f"取り込みました: {s.id}" in res.output
    # the same set again -> nothing new
    res = runner.invoke(app, ["import", "--join", str(a), str(b)])
    assert res.exit_code == 0, res.output
    assert "取り込み済みのためスキップ: 2 ファイル" in res.output and "まとめました" not in res.output


def test_import_join_overlap_exits_2(cfg, repo, make_wav, tmp_path):
    a = make_wav(tmp_path / "in" / "TX01_MIC001_20261126_130000_orig.wav", 10.0)
    b = make_wav(tmp_path / "in" / "TX01_MIC002_20261126_130002_orig.wav", 2.5)
    res = runner.invoke(app, ["import", "--join", str(a), str(b)])
    assert res.exit_code == 2
    assert "重なっています" in res.output
    assert repo.list_sessions() == []


def test_import_without_join_imports_each_file(cfg, repo, make_wav, tmp_path, monkeypatch):
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: None)
    a = make_wav(tmp_path / "in" / "TX01_MIC001_20261126_130000_orig.wav", 2.0)
    b = make_wav(tmp_path / "in" / "TX01_MIC002_20261126_130002_orig.wav", 2.5)
    res = runner.invoke(app, ["import", str(a), str(b)])
    assert res.exit_code == 0, res.output
    assert len(repo.list_sessions()) == 2 and "まとめました" not in res.output
