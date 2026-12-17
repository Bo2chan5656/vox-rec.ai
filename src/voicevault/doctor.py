"""``voicevault doctor`` environment checks (owner: E; design §9, OPS-02).

Every check is isolated: an exception inside one becomes a ``warn`` for that check and never aborts
the run. Checks are read-only and local; the only network access is the optional gated-model check
(``online=True``, i.e. ``doctor --online``), and the LLM check, which only talks to a loopback address.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from voicevault import system
from voicevault.colab.cli import ColabCLI
from voicevault.paths import Paths

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.doctor")

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"
LOW_DISK_WARN_GB = 20
LOW_DISK_FAIL_GB = 3
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | info
    detail: str
    hint: str | None = None


# --- helpers ---------------------------------------------------------------------------------


def mask_secret(value: str) -> str:
    """Show only the prefix and the last 4 characters of a secret (``hf_…abcd``)."""
    if len(value) <= 8:
        return "*" * len(value)
    prefix = value[:3] if value.startswith("hf_") else ""
    return f"{prefix}…{value[-4:]}"


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout if res.returncode == 0 else None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _gb(n: float) -> str:
    return f"{n / 1024**3:.1f} GB"


def total_ram_bytes() -> int | None:
    out = _run(["sysctl", "-n", "hw.memsize"])
    try:
        return int(out.strip()) if out else None
    except ValueError:
        return None


def ollama_root(base_url: str) -> str:
    """``http://127.0.0.1:11434/v1`` -> ``http://127.0.0.1:11434``."""
    url = base_url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def is_local_url(url: str) -> bool:
    try:
        return (urlparse(url).hostname or "") in LOOPBACK_HOSTS
    except ValueError:
        return False


# --- individual checks -----------------------------------------------------------------------


def check_python(cfg: Config) -> list[Check]:
    v = sys.version_info
    out = [
        Check(
            "Python",
            OK if v >= (3, 12) else FAIL,
            f"Python {v.major}.{v.minor}.{v.micro}",
            None if v >= (3, 12) else "Python 3.12 を使ってください（uv sync で .venv を作り直せます）",
        )
    ]
    in_venv = sys.prefix != sys.base_prefix
    out.append(
        Check(
            "仮想環境",
            OK if in_venv else WARN,
            sys.prefix if in_venv else "仮想環境の外で動いています",
            None if in_venv else "uv run voicevault … で実行してください",
        )
    )
    return out


def check_ffmpeg(cfg: Config) -> list[Check]:
    out = []
    for tool in ("ffmpeg", "ffprobe"):
        found = system.which(tool)
        out.append(
            Check(tool, OK, found)
            if found
            else Check(tool, FAIL, "見つかりません", "brew install ffmpeg でインストールしてください")
        )
    return out


def check_asr(cfg: Config) -> list[Check]:
    engine = cfg.asr.engine
    if engine == "fake":
        return [Check("ASR", INFO, "fake エンジンを使う設定です（テスト用）")]
    out: list[Check] = []
    binary = cfg.asr.whisper_cpp.binary
    cli = system.which(binary)
    need_cpp = engine == "whisper_cpp"
    out.append(
        Check(f"ASR: {binary}", OK, cli)
        if cli
        else Check(
            f"ASR: {binary}",
            FAIL if need_cpp else WARN,
            "見つかりません",
            "brew install whisper-cpp でインストールしてください",
        )
    )
    model_path = None
    model_note = None
    try:
        from voicevault.pipeline.asr.models import resolve_whisper_cpp_model

        model_path = resolve_whisper_cpp_model(cfg)
    except (NotImplementedError, ImportError):
        model_note = "モデルの確認処理がまだ実装されていません"
    if model_path:
        out.append(Check("ASR: モデルファイル", OK, str(model_path)))
    else:
        out.append(
            Check(
                "ASR: モデルファイル",
                FAIL if need_cpp else WARN,
                model_note or f"{cfg.asr.whisper_cpp.model_file} が見つかりません",
                "voicevault models pull asr でダウンロードしてください",
            )
        )
    fw = _has_module("faster_whisper")
    out.append(
        Check("ASR: faster-whisper", OK, "インストール済み")
        if fw
        else Check(
            "ASR: faster-whisper",
            FAIL if engine == "faster_whisper" else INFO,
            "インストールされていません（任意）",
            "uv sync --extra faster で入れられます",
        )
    )
    # Same order as asr.base.select_engine_name (whisper.cpp first, then faster-whisper).
    if bool(cli) and bool(model_path) and engine in ("auto", "whisper_cpp"):
        usable = "whisper.cpp"
    elif fw and engine in ("auto", "faster_whisper"):
        usable = "faster-whisper"
    else:
        usable = ""
    out.append(
        Check("ASR: 使えるエンジン", OK, f"文字起こしを実行できます（{usable}）")
        if usable
        else Check(
            "ASR: 使えるエンジン",
            FAIL,
            "文字起こしに使えるエンジンがありません",
            "whisper-cli とモデル（models pull asr）、または faster-whisper を用意してください",
        )
    )
    return out


def check_vad(cfg: Config) -> list[Check]:
    """The VAD backend preprocess will use (pipeline.vad.resolve_backend)."""
    from voicevault.pipeline import vad

    try:
        backend = vad.resolve_backend(cfg)
    except RuntimeError as e:  # explicit silero without onnxruntime
        return [Check("VAD", FAIL, str(e))]
    if backend == "silero":
        return [Check("VAD", OK, "Silero VAD")]
    if cfg.preprocess.vad.backend == "energy":
        return [Check("VAD", OK, "エネルギー方式（設定どおり）")]
    return [
        Check(
            "VAD",
            INFO,
            "エネルギー方式（Silero VAD は使っていません）",
            "Silero VAD を使うには uv sync --extra vad で onnxruntime を入れ、"
            "preprocess.vad.backend を silero にしてください（モデルは初回に自動で取得します）",
        )
    ]


def check_diarization(cfg: Config, online: bool = False) -> list[Check]:
    if not cfg.diarization.enabled:
        return [Check("話者分離", INFO, "無効の設定です")]
    if cfg.diarization.pipeline == "fake":
        return [Check("話者分離", INFO, "fake パイプラインを使う設定です（テスト用）")]
    out: list[Check] = []
    has_pyannote = _has_module("pyannote.audio")
    out.append(
        Check("話者分離: pyannote.audio", OK, "インストール済み")
        if has_pyannote
        else Check(
            "話者分離: pyannote.audio",
            WARN,
            "インストールされていません（話者分離は動きません）",
            "uv sync --extra diarize で入れられます",
        )
    )
    from voicevault.secrets import get_secret

    token = get_secret("hf_token")
    out.append(
        Check("話者分離: Hugging Face トークン", OK, f"設定済み（{mask_secret(token)}）")
        if token
        else Check(
            "話者分離: Hugging Face トークン",
            WARN,
            "設定されていません",
            "Hugging Face でモデルの利用条件に同意し、voicevault config set-secret hf_token で"
            "キーチェーンに保存してください（環境変数 HF_TOKEN でも可）",
        )
    )
    if online:
        out.append(_check_gated_access(cfg, token))
    else:
        out.append(
            Check(
                "話者分離: モデルの利用条件",
                INFO,
                "確認していません（通信が発生するため）",
                "voicevault doctor --online で確認できます",
            )
        )
    return out


def _check_gated_access(cfg: Config, token: str | None) -> Check:
    name = "話者分離: モデルの利用条件"
    repo = cfg.diarization.pipeline
    if not token:
        return Check(name, WARN, "トークンがないため確認できません")
    try:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            auth_check(repo, token=token)
        except GatedRepoError:
            return Check(
                name, FAIL, f"{repo} の利用条件に同意していません", f"https://huggingface.co/{repo} で同意してください"
            )
        except RepositoryNotFoundError:
            return Check(name, FAIL, f"{repo} にアクセスできません（トークンまたはモデル名を確認してください）")
        return Check(name, OK, f"{repo} にアクセスできます")
    except Exception as e:  # noqa: BLE001 - network errors etc.
        return Check(name, WARN, f"確認できませんでした: {type(e).__name__}")


def check_llm(cfg: Config) -> list[Check]:
    provider = cfg.llm.provider
    if provider == "fake":
        return [Check("LLM", INFO, "fake プロバイダーを使う設定です（テスト用）")]
    base = cfg.llm.base_url
    if not is_local_url(base):
        return [
            Check(
                "LLM",
                WARN,
                f"ローカル以外のサーバーを使う設定です（{urlparse(base).hostname}）",
                "文字起こしの内容が外部に送られます。意図した設定か確認してください",
            )
        ]
    import httpx

    url = ollama_root(base) + "/api/tags"
    try:
        resp = httpx.get(url, timeout=2.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as e:  # noqa: BLE001
        return [
            Check(
                "LLM: Ollama",
                WARN,
                f"{ollama_root(base)} に接続できません（{type(e).__name__}）",
                "Ollama を起動してください（ollama serve、またはアプリを開く）",
            )
        ]
    out = [Check("LLM: Ollama", OK, f"{ollama_root(base)} に接続できました（モデル {len(models)} 件）")]
    wanted = cfg.llm.model
    present = wanted in models or any(m.split(":")[0] == wanted and wanted.count(":") == 0 for m in models)
    out.append(
        Check("LLM: モデル", OK, f"{wanted} が使えます")
        if present
        else Check(
            "LLM: モデル", WARN, f"{wanted} がありません", f"ollama pull {wanted}（または voicevault models pull llm）"
        )
    )
    return out


def check_mic_permission(cfg: Config) -> list[Check]:
    status = system.mic_permission_status()
    note = "launchd から起動したプロセスでは結果が異なることがあります（実機で確認してください）"
    if status == "authorized":
        return [Check("マイクの使用許可", OK, "許可されています（このプロセス）。" + note)]
    if status in ("denied", "restricted"):
        return [
            Check(
                "マイクの使用許可",
                FAIL,
                f"許可されていません（{status}）。許可がないと録音が無音になります",
                "システム設定のプライバシーとセキュリティ > マイク で、使っているアプリを許可してください",
            )
        ]
    if status == "not_determined":
        return [
            Check(
                "マイクの使用許可",
                WARN,
                "まだ確認されていません。" + note,
                "voicevault rec start などで一度録音を試してください",
            )
        ]
    return [Check("マイクの使用許可", INFO, "状態を取得できません。" + note)]


def check_filevault(cfg: Config) -> list[Check]:
    out = _run(["fdesetup", "status"])
    if out is None:
        return [
            Check(
                "FileVault",
                INFO,
                "状態を取得できません",
                "システム設定 > プライバシーとセキュリティ で確認してください",
            )
        ]
    if "FileVault is On" in out:
        return [Check("FileVault", OK, "有効です")]
    if "FileVault is Off" in out:
        return [
            Check(
                "FileVault",
                WARN,
                "無効です",
                "録音データを守るため、システム設定で FileVault を有効にすることをおすすめします",
            )
        ]
    return [Check("FileVault", INFO, out.strip().splitlines()[0] if out.strip() else "不明")]


def check_data_dir(cfg: Config) -> list[Check]:
    paths = Paths.from_config(cfg)
    d = paths.data_dir
    if not d.exists():
        return [Check("データフォルダ", INFO, f"{d} はまだ作成されていません（初回の実行時に作られます）")]
    out: list[Check] = []
    mode = stat.S_IMODE(d.stat().st_mode)
    out.append(
        Check("データフォルダ", OK, f"{d}（権限 {mode:04o}）")
        if mode == 0o700
        else Check("データフォルダ", WARN, f"{d} の権限が {mode:04o} です（0700 が必要）", f"chmod 700 {d}")
    )
    free = shutil.disk_usage(d).free
    free_gb = free / 1024**3
    if free_gb < LOW_DISK_FAIL_GB:
        out.append(Check("空き容量", FAIL, f"{_gb(free)}（残りわずかです）", "不要なファイルを削除してください"))
    elif free_gb < LOW_DISK_WARN_GB:
        out.append(Check("空き容量", WARN, f"{_gb(free)}", "長時間の録音とモデルのために余裕を持たせてください"))
    else:
        out.append(Check("空き容量", OK, _gb(free)))
    return out


def ram_recommendation(mem_bytes: int) -> str:
    gb = mem_bytes / 1024**3
    if gb >= 30:
        return "LLM は 14B 前後まで、whisper は q5_0 か fp16 が使えます"
    if gb >= 15:
        return "LLM は 7〜9B（例: qwen3:8b）、whisper は q5_0 を推奨します。同時に複数のモデルは読み込みません"
    if gb >= 7:
        return "LLM は 3〜4B まで、whisper は q5_0 を推奨します。重い処理は Colab に任せることを検討してください"
    return "メモリが少ないため、要約は Colab か外部の LLM に任せることを検討してください"


def check_ram(cfg: Config) -> list[Check]:
    mem = total_ram_bytes()
    if mem is None:
        return [Check("メモリ", INFO, "容量を取得できません")]
    return [Check("メモリ", INFO, f"{mem / 1024**3:.0f} GB。{ram_recommendation(mem)}")]


def check_audio_devices(cfg: Config) -> list[Check]:
    from voicevault import probe

    out: list[Check] = []
    inputs = probe.audio_inputs()
    names = [d["name"] for d in inputs]
    rx = [n for n in names if "wireless mic rx" in n.lower()]
    if rx:
        out.append(Check("入力デバイス: DJI レシーバー", OK, f"{rx[0]} が接続されています"))
    else:
        out.append(
            Check(
                "入力デバイス: DJI レシーバー",
                INFO,
                "Wireless Mic Rx は接続されていません",
                "ライブ録音・自動録音にはレシーバーを USB で接続してください",
            )
        )
    out.append(Check("入力デバイス", INFO, "、".join(names) if names else "入力デバイスがありません"))
    bt = [
        b
        for b in probe.bluetooth_devices()
        if b.get("connected")
        and str(b.get("minor_type") or "").lower() in ("headset", "headphones", "microphone", "speaker", "hands-free")
    ]
    out.append(
        Check("Bluetooth の音声機器", INFO, "、".join(b["name"] for b in bt))
        if bt
        else Check("Bluetooth の音声機器", INFO, "接続中の機器はありません")
    )
    return out


def check_launchd(cfg: Config) -> list[Check]:
    from voicevault import launchd

    status = launchd.agent_status()
    out: list[Check] = []
    run = status.get(launchd.RUNONCE_LABEL, {})
    if run.get("loaded"):
        out.append(Check("launchd: run-once", OK, f"登録済み（pid {run.get('pid', '-')}）"))
    elif run.get("installed"):
        out.append(
            Check(
                "launchd: run-once",
                WARN,
                "plist はありますが読み込まれていません",
                "voicevault install-agent をやり直してください",
            )
        )
    else:
        out.append(
            Check(
                "launchd: run-once",
                WARN,
                "登録されていません（TX の接続で自動処理が始まりません）",
                "voicevault install-agent",
            )
        )
    watch = status.get(launchd.WATCH_LABEL, {})
    want = cfg.input.auto_record.enabled
    if want and not (watch.get("installed") and watch.get("loaded")):
        out.append(
            Check(
                "launchd: watch",
                WARN,
                "自動録音が ON ですが監視プロセスが登録されていません",
                "voicevault install-agent",
            )
        )
    elif not want and watch.get("installed"):
        out.append(
            Check(
                "launchd: watch",
                WARN,
                "自動録音が OFF ですが監視プロセスが登録されています",
                "voicevault install-agent で外せます",
            )
        )
    elif want:
        out.append(Check("launchd: watch", OK, f"登録済み（pid {watch.get('pid', '-')}）"))
    else:
        out.append(Check("launchd: watch", INFO, "自動録音が OFF のため登録していません"))
    return out


def check_run_condition(cfg: Config) -> list[Check]:
    if cfg.run_condition == "immediate":
        return [
            Check(
                "実行条件",
                WARN,
                "immediate: バッテリー駆動でも処理を始めます",
                "ファンレスの MacBook Air は長時間の処理で性能が落ちます。on_power を推奨します",
            )
        ]
    return [Check("実行条件", INFO, cfg.run_condition)]


def check_loop_recording(cfg: Config) -> list[Check]:
    return [
        Check(
            "TX のループ録音",
            INFO,
            "TX の容量がいっぱいになると古い録音が上書きされることがあります",
            "TX のループ録音の設定を確認し、こまめに取り込んでください（取り込みのたびに残り容量を表示します）",
        )
    ]


LOW_COLAB_BALANCE = 10.0


def check_colab(cfg: Config) -> list[Check]:
    """Colab readiness: only when Colab is enabled or a preset other than ``local`` is chosen."""
    if not cfg.colab.enabled and cfg.processing.preset == "local":
        return []
    from voicevault.colab.errors import ColabAuthRequired, ColabError
    from voicevault.jobs.locations import resolve_location
    from voicevault.models import Step

    out: list[Check] = []
    if not cfg.colab.enabled:
        out.append(
            Check(
                "Colab: 有効化",
                WARN,
                f"preset は {cfg.processing.preset} ですが colab.enabled が false のため、Mac で処理します",
                "voicevault colab enable で有効にできます",
            )
        )
    cli = ColabCLI(cfg, Paths.from_config(cfg))
    binary = cli.binary()
    if not binary:
        out.append(
            Check(
                "Colab: CLI",
                FAIL,
                f"{cfg.colab.cli} が見つかりません",
                "uv tool install google-colab-cli でインストールしてください",
            )
        )
        return out
    out.append(Check("Colab: CLI", OK, binary))
    try:
        usage = cli.usage()
    except ColabAuthRequired:
        out.append(
            Check(
                "Colab: ログイン",
                FAIL,
                "ログインしていません",
                "ターミナルで colab usage を一度実行し、Google アカウントでログインしてください",
            )
        )
        return out
    except ColabError as e:
        out.append(Check("Colab: ログイン", WARN, f"状態を確認できません: {e}"))
        return out
    out.append(Check("Colab: ログイン", OK, "ログイン済み"))
    balance = usage.get("balance")
    if balance is None:
        out.append(Check("Colab: 残高", INFO, "コンピュートユニットの残りを取得できません"))
    elif balance < LOW_COLAB_BALANCE:
        out.append(
            Check(
                "Colab: 残高",
                WARN,
                f"コンピュートユニットの残りが少なくなっています（{balance:g}）",
                "Colab のコンピュートユニットを追加するか、Pro プランを確認してください",
            )
        )
    else:
        out.append(Check("Colab: 残高", OK, f"コンピュートユニット {balance:g}"))
    if (
        cfg.diarization.enabled
        and cfg.diarization.pipeline != "fake"
        and resolve_location(cfg, None, Step.diarize) == "colab"
    ):
        from voicevault.secrets import get_secret

        token = get_secret("hf_token")
        out.append(
            Check(
                "Colab: Hugging Face トークン",
                OK,
                f"設定済み（{mask_secret(token)}）",
            )
            if token
            else Check(
                "Colab: Hugging Face トークン",
                FAIL,
                "話者分離を Colab で行いますが、トークンが設定されていません",
                "voicevault config set-secret hf_token でキーチェーンに保存してください",
            )
        )
    return out


def check_network(cfg: Config) -> list[Check]:
    dests = ["huggingface.co（モデルのダウンロード時のみ: 文字起こし・話者分離のモデル）"]
    if cfg.llm.provider != "fake":
        host = urlparse(cfg.llm.base_url).netloc
        dests.append(f"{host}（LLM。{'ローカル' if is_local_url(cfg.llm.base_url) else 'ローカル以外'}）")
    detail = "、".join(dests) + "。テレメトリーは送りません"
    out = [Check("通信先", INFO, detail)]
    if cfg.privacy.default_allow_external_text:
        out.append(
            Check(
                "外部送信の許可",
                WARN,
                "文字起こしの外部送信が既定で許可されています",
                "privacy.default_allow_external_text を false にすると安全です",
            )
        )
    return out


# --- run -------------------------------------------------------------------------------------


def _checks(cfg: Config, online: bool) -> list[tuple[str, Callable[[], list[Check]]]]:
    return [
        ("Python", lambda: check_python(cfg)),
        ("ffmpeg", lambda: check_ffmpeg(cfg)),
        ("ASR", lambda: check_asr(cfg)),
        ("VAD", lambda: check_vad(cfg)),
        ("話者分離", lambda: check_diarization(cfg, online)),
        ("LLM", lambda: check_llm(cfg)),
        ("マイクの使用許可", lambda: check_mic_permission(cfg)),
        ("FileVault", lambda: check_filevault(cfg)),
        ("データフォルダ", lambda: check_data_dir(cfg)),
        ("メモリ", lambda: check_ram(cfg)),
        ("入力デバイス", lambda: check_audio_devices(cfg)),
        ("launchd", lambda: check_launchd(cfg)),
        ("実行条件", lambda: check_run_condition(cfg)),
        ("TX のループ録音", lambda: check_loop_recording(cfg)),
        ("Colab", lambda: check_colab(cfg)),
        ("通信先", lambda: check_network(cfg)),
    ]


def run_checks(cfg: Config, *, online: bool = False) -> list[Check]:
    """Run every check. ``online`` enables checks that need the network (gated-model access).

    A check that raises is reported as a ``warn``; this function itself does not raise.
    """
    results: list[Check] = []
    for name, fn in _checks(cfg, online):
        try:
            results.extend(fn())
        except Exception as e:  # noqa: BLE001 - one broken check must not hide the others
            log.warning("doctor check %s crashed: %s", name, e)
            results.append(Check(name, WARN, f"確認中にエラーが発生しました（{type(e).__name__}: {e}）"))
    return results


def has_failures(checks: list[Check]) -> bool:
    return any(c.status == FAIL for c in checks)


__all__ = ["Check", "has_failures", "mask_secret", "run_checks"]
