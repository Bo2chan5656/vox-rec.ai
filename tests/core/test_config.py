import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from voicevault import config as config_mod
from voicevault.config import (
    Config,
    config_dir,
    default_config_path,
    dump_config_yaml,
    load_config,
    save_config,
    set_config_value,
    write_default_config,
)


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEVAULT_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("VOICEVAULT_CONFIG", raising=False)
    monkeypatch.delenv("VOICEVAULT_DATA_DIR", raising=False)
    return tmp_path


def test_defaults_match_bundled_yaml():
    from ruamel.yaml import YAML

    data = YAML(typ="safe").load(config_mod._default_yaml_text())
    assert Config.model_validate(data).model_dump() == Config().model_dump()


def test_defaults_values():
    c = Config()
    assert c.data_dir == Path.home() / "VoiceVault"
    assert c.run_condition == "on_power"
    assert c.input.live.devices == ["Wireless Mic Rx"]
    assert c.input.import_.merge_max_gap_seconds == 2
    assert c.diarization.num_speakers == "auto"
    assert c.asr.whisper_cpp.model_path is None
    assert c.ui.port == 8765


def test_load_missing_file_gives_defaults(isolated_env):
    c = load_config()
    assert c.asr.engine == "auto"
    assert c.source_path == default_config_path()
    # default user dirs follow VOICEVAULT_CONFIG_DIR
    assert c.input.profiles_dir == config_dir() / "devices"
    assert c.summary.templates_dir == config_dir() / "templates"


def test_paths_config_and_env(isolated_env, monkeypatch):
    assert config_dir() == isolated_env / "cfg"
    assert default_config_path() == isolated_env / "cfg" / "config.yaml"
    monkeypatch.setenv("VOICEVAULT_CONFIG", str(isolated_env / "other.yaml"))
    assert default_config_path() == isolated_env / "other.yaml"


def test_data_dir_env_override_and_tilde(isolated_env, monkeypatch):
    p = isolated_env / "c.yaml"
    p.write_text("data_dir: ~/somewhere\n")
    assert load_config(p).data_dir == Path.home() / "somewhere"
    monkeypatch.setenv("VOICEVAULT_DATA_DIR", str(isolated_env / "d"))
    c = load_config(p)
    assert c.data_dir == isolated_env / "d"
    # env override is not written back
    save_config(c, p)
    assert "~/somewhere" in p.read_text()


def test_round_trip_keeps_comments(isolated_env):
    p = write_default_config()
    original = p.read_text()
    save_config(load_config())
    assert p.read_text() == original

    c = load_config()
    c.llm.model = "gemma3:12b"
    c.input.live.devices = ["Wireless Mic Rx", "DJI Mic"]
    save_config(c)
    text = p.read_text()
    assert "# 録音・文字起こし・DB の置き場所" in text
    assert "コンテキスト長" in text
    reloaded = load_config()
    assert reloaded.llm.model == "gemma3:12b"
    assert reloaded.input.live.devices == ["Wireless Mic Rx", "DJI Mic"]
    # untouched values stay exactly as written
    assert "data_dir: ~/VoiceVault" in text
    assert "model_path: null" in text


def test_write_default_config_no_overwrite(isolated_env):
    p = write_default_config()
    p.write_text("mode: local\n")
    with pytest.raises(FileExistsError):
        write_default_config()
    write_default_config(overwrite=True)
    assert "auto_record" in p.read_text()


def test_set_config_value_keeps_comments_and_coerces(isolated_env):
    c = set_config_value("input.auto_record.enabled", "true")  # creates the file
    assert c.input.auto_record.enabled is True
    text = default_config_path().read_text()
    assert re.search(r"\n    enabled: true +# 自動録音（TX の電源と連動）\n", text)
    c = set_config_value("diarization.num_speakers", "3")
    assert c.diarization.num_speakers == 3
    assert "num_speakers: 3" in default_config_path().read_text()
    c = set_config_value("input.import.delete_after_import", True)  # alias key
    assert c.input.import_.delete_after_import is True


def test_set_config_value_partial_file(isolated_env):
    p = default_config_path()
    p.parent.mkdir(parents=True)
    p.write_text("# my config\nmode: local\n")
    c = set_config_value("llm.model", "x:1b")
    assert c.llm.model == "x:1b"
    assert p.read_text().startswith("# my config\n")


def test_set_config_value_errors(isolated_env):
    with pytest.raises(KeyError):
        set_config_value("asr.nope", 1)
    with pytest.raises(KeyError):
        set_config_value("asr", 1)
    with pytest.raises(ValidationError):
        set_config_value("run_condition", "sometimes")


def test_unknown_keys_warn_and_ignore(isolated_env, caplog):
    p = isolated_env / "c.yaml"
    p.write_text("bogus: 1\nasr:\n  engine: fake\n  nope: 2\n")
    with caplog.at_level("WARNING", logger="voicevault.config"):
        c = load_config(p)
    assert c.asr.engine == "fake"
    assert "bogus" in caplog.text and "nope" in caplog.text


def test_dump_config_yaml(isolated_env):
    text = dump_config_yaml(load_config())
    assert "import:" in text
    assert "engine: auto" in text


def test_cfg_fixture_uses_fakes(cfg):
    assert cfg.asr.engine == "fake"
    assert cfg.diarization.pipeline == "fake"
    assert cfg.llm.provider == "fake"
    assert load_config().llm.provider == "fake"  # persisted for CLI calls


# --- Phase 1b: processing / colab (design §13.2) -------------------------------------------


def test_processing_and_colab_defaults():
    c = Config()
    assert c.processing.preset == "local"
    assert c.processing.steps == {}
    assert c.processing.colab_fallback_hours == 24
    assert c.colab.enabled is False
    assert c.colab.cli == "colab"
    assert c.colab.accelerators == ["L4", "T4"]
    assert c.colab.allocate_rounds == 3
    assert c.colab.allocate_backoff_seconds == 20
    assert c.colab.session_prefix == "voicevault"
    assert c.colab.command_timeout_seconds == 300
    assert c.colab.exec_timeout_seconds == 3600
    assert c.colab.purge_cli_history is True
    assert c.colab.part_minutes == 10
    assert c.colab.upload_format == "flac"
    assert c.colab.asr.model == "large-v3"
    assert c.colab.asr.compute_type == "float16"
    assert c.colab.asr.beam_size == 5
    assert c.colab.asr.vad_filter is True
    assert c.colab.llm.model == "qwen3:30b-a3b-instruct-2507-q4_K_M"
    assert c.colab.llm.models_by_accelerator == {"T4": "qwen3:14b"}
    assert c.colab.llm.num_ctx == 16384


def test_bundled_yaml_has_colab_sections():
    from ruamel.yaml import YAML

    data = YAML(typ="safe").load(config_mod._default_yaml_text())
    assert set(data["colab"]) >= {
        "enabled",
        "cli",
        "accelerators",
        "allocate_rounds",
        "allocate_backoff_seconds",
        "session_prefix",
        "command_timeout_seconds",
        "exec_timeout_seconds",
        "purge_cli_history",
        "part_minutes",
        "upload_format",
        "asr",
        "llm",
    }
    assert set(data["processing"]) == {"preset", "steps", "colab_fallback_hours"}


def test_legacy_colab_config_still_loads(isolated_env, caplog):
    p = isolated_env / "c.yaml"
    p.write_text(
        "processing:\n  preset: local\n  steps: {}\n  colab_fallback_hours: 24\n"
        'colab:\n  enabled: false\n  drive_dir: ""\n  upload_format: opus\n'
        "  delete_after_pull: true\n  view_export: false\n"
    )
    with caplog.at_level("WARNING", logger="voicevault.config"):
        c = load_config(p)
    assert "unknown config key" not in caplog.text
    assert c.colab.upload_format == "opus"
    assert c.colab.accelerators == ["L4", "T4"]  # new fields take their defaults


def test_processing_validation(isolated_env):
    p = isolated_env / "c.yaml"
    p.write_text("processing:\n  preset: colab-text\n  steps: { diarize: local, summarize: colab }\n")
    c = load_config(p)
    assert c.processing.preset == "colab-text"
    assert c.processing.steps == {"diarize": "local", "summarize": "colab"}
    p.write_text("processing:\n  preset: cloud\n")
    with pytest.raises(ValidationError):
        load_config(p)
    p.write_text("processing:\n  steps: { diarize: gpu }\n")
    with pytest.raises(ValidationError):
        load_config(p)


def test_colab_round_trip_and_set_value(isolated_env):
    p = write_default_config()
    original = p.read_text()
    save_config(load_config())
    assert p.read_text() == original

    c = set_config_value("colab.enabled", "true")
    assert c.colab.enabled is True
    c = set_config_value("processing.preset", "colab")
    assert c.processing.preset == "colab"
    c = set_config_value("colab.asr.model", "large-v3-turbo")  # nested section
    assert c.colab.asr.model == "large-v3-turbo"
    c = set_config_value("colab.llm.num_ctx", "8192")
    assert c.colab.llm.num_ctx == 8192
    with pytest.raises(ValidationError):
        set_config_value("processing.preset", "cloud")
    with pytest.raises(KeyError):
        set_config_value("colab.asr", "x")

    c = load_config()
    c.processing.steps = {"diarize": "local"}
    c.colab.accelerators = ["L4"]
    save_config(c)
    text = p.read_text()
    assert "全体のスイッチ" in text  # comments survive
    reloaded = load_config()
    assert reloaded.processing.steps == {"diarize": "local"}
    assert reloaded.colab.accelerators == ["L4"]
    assert reloaded.colab.asr.model == "large-v3-turbo"

    shown = dump_config_yaml(reloaded)
    assert "session_prefix: voicevault" in shown and "model: large-v3-turbo" in shown
