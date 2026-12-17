"""``voicevault device probe``: inspect connected devices, emit a profile template (owner: E; design §9, OPS-03).

Strictly read-only: volumes under ``/Volumes`` are only listed, stat'ed, read with ``ffprobe`` and a RIFF
header scan; nothing is ever written to them. Every section is guarded, so a failing source ends up
in ``probe["errors"]`` instead of an exception.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voicevault import system
from voicevault.ids import now_iso

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.probe")

VOLUMES_DIR = Path("/Volumes")
AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".m4a", ".aac", ".aif", ".aiff", ".ogg", ".opus", ".wma"})
TREE_DEPTH = 3
TREE_MAX_ENTRIES = 200
AUDIO_SCAN_DEPTH = 6
AUDIO_MAX_FILES = 500
PROBE_FILE_COUNT = 5
DJI_VENDOR_ID = "2ca3"
DJI_RECEIVER_USB_ID = "2ca3:4011"
PLACEHOLDER = "<要確認>"

_MOUNT_RE = re.compile(r"^(?P<dev>\S+) on (?P<mp>.+) \((?P<opts>[^)]*)\)$")
_HEX_RE = re.compile(r"0x([0-9a-fA-F]+)")


# --- system_profiler helpers (shared with doctor) ----------------------------------------------


def system_profiler_json(data_type: str, timeout: float = 25) -> dict | None:
    """``system_profiler <type> -json`` parsed, or None (not macOS / failure)."""
    exe = system.which("system_profiler")
    if not exe or not system.is_macos():
        return None
    try:
        res = subprocess.run([exe, data_type, "-json"], capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode != 0:
            return None
        return json.loads(res.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        log.debug("system_profiler %s failed: %s", data_type, e)
        return None


def _hex4(value: Any) -> str | None:
    """Normalize ``"0x2ca3  (DJI)"`` / ``"0x04A9"`` to ``"2ca3"`` (4 lowercase hex digits)."""
    m = _HEX_RE.search(str(value or ""))
    return m.group(1).lower().zfill(4) if m else None


def parse_usb_devices(data: dict | None) -> list[dict]:
    """Flatten the nested ``SPUSBDataType`` tree into a list of devices with vendor/product IDs."""
    out: list[dict] = []

    def walk(items: list) -> None:
        for it in items or []:
            if not isinstance(it, dict):
                continue
            vid, pid = _hex4(it.get("vendor_id")), _hex4(it.get("product_id"))
            if vid or pid:
                out.append(
                    {
                        "name": it.get("_name"),
                        "vendor_id": vid,
                        "product_id": pid,
                        "usb_id": f"{vid}:{pid}" if vid and pid else None,
                        "manufacturer": it.get("manufacturer"),
                        "serial_number": it.get("serial_num"),
                        "speed": it.get("device_speed"),
                        "is_dji": vid == DJI_VENDOR_ID,
                    }
                )
            walk(it.get("_items") or [])

    for bus in (data or {}).get("SPUSBDataType", []) or []:
        walk([bus] if ("vendor_id" in bus or "product_id" in bus) else bus.get("_items") or [])
    return out


def usb_devices() -> list[dict]:
    return parse_usb_devices(system_profiler_json("SPUSBDataType"))


def parse_audio_devices(data: dict | None) -> list[dict]:
    """Devices from ``SPAudioDataType`` (CoreAudio view: transport, channels, sample rate)."""
    out: list[dict] = []
    for group in (data or {}).get("SPAudioDataType", []) or []:
        for it in group.get("_items") or []:
            out.append(
                {
                    "name": str(it.get("_name", "")).replace("‎", "").strip(),
                    "manufacturer": it.get("coreaudio_device_manufacturer"),
                    "transport": str(it.get("coreaudio_device_transport", "")).replace("coreaudio_device_type_", ""),
                    "input_channels": it.get("coreaudio_device_input"),
                    "output_channels": it.get("coreaudio_device_output"),
                    "sample_rate": it.get("coreaudio_device_srate"),
                    "default_input": it.get("coreaudio_default_audio_input_device") == "spaudio_yes",
                }
            )
    return out


def parse_bluetooth(data: dict | None) -> list[dict]:
    """Devices from ``SPBluetoothDataType`` (connected and paired-but-absent)."""
    out: list[dict] = []
    for ctrl in (data or {}).get("SPBluetoothDataType", []) or []:
        for key, connected in (("device_connected", True), ("device_not_connected", False)):
            for entry in ctrl.get(key) or []:
                if not isinstance(entry, dict):
                    continue
                for name, props in entry.items():
                    props = props if isinstance(props, dict) else {}
                    out.append(
                        {
                            "name": name,
                            "connected": connected,
                            "minor_type": props.get("device_minorType"),
                            "vendor_id": _hex4(props.get("device_vendorID")),
                            "product_id": _hex4(props.get("device_productID")),
                            "services": props.get("device_services"),
                        }
                    )
    return out


def bluetooth_devices() -> list[dict]:
    return parse_bluetooth(system_profiler_json("SPBluetoothDataType"))


def audio_inputs() -> list[dict]:
    """Input devices from PortAudio (read-only ``sounddevice.query_devices()``)."""
    import sounddevice as sd

    out: list[dict] = []
    try:
        default_in = sd.default.device[0]
    except Exception:  # noqa: BLE001
        default_in = None
    apis = sd.query_hostapis()
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) <= 0:
            continue
        api = apis[d["hostapi"]]["name"] if d.get("hostapi") is not None and d["hostapi"] < len(apis) else None
        out.append(
            {
                "index": i,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "default_samplerate": d.get("default_samplerate"),
                "hostapi": api,
                "default": i == default_in,
            }
        )
    return out


# --- volumes ---------------------------------------------------------------------------------


def _mount_table() -> dict[str, dict]:
    """``{mountpoint: {device, fs, options}}`` from ``mount`` (empty on failure)."""
    try:
        res = subprocess.run(["mount"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    table: dict[str, dict] = {}
    for line in res.stdout.splitlines():
        m = _MOUNT_RE.match(line.strip())
        if not m:
            continue
        opts = [o.strip() for o in m["opts"].split(",")]
        table[m["mp"]] = {"device": m["dev"], "fs": opts[0] if opts else None, "options": opts[1:]}
    return table


def list_volumes(volumes_dir: Path = VOLUMES_DIR) -> list[Path]:
    """External volumes: ``/Volumes/*`` except the boot volume and system (``nobrowse``) volumes."""
    if not volumes_dir.is_dir():
        return []
    mounts = _mount_table()
    out: list[Path] = []
    for entry in sorted(volumes_dir.iterdir(), key=lambda p: p.name.lower()):
        try:
            if entry.is_symlink() and entry.resolve() == Path("/"):
                continue  # boot volume
            info = mounts.get(str(entry))
            if info and "nobrowse" in info["options"]:
                continue
            if entry.is_dir():
                out.append(entry)
        except OSError:
            continue
    return out


def _tree(root: Path) -> list[dict]:
    """Depth-limited, size-capped listing (read-only). Hidden directories are listed but not entered."""
    entries: list[dict] = []

    def walk(d: Path, depth: int) -> None:
        try:
            with os.scandir(d) as it:
                children = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return
        for e in children:
            if len(entries) >= TREE_MAX_ENTRIES:
                return
            try:
                is_dir = e.is_dir(follow_symlinks=False)
                size = None if is_dir else e.stat(follow_symlinks=False).st_size
            except OSError:
                continue
            entries.append({"path": str(Path(e.path).relative_to(root)) + ("/" if is_dir else ""), "size": size})
            if is_dir and depth < TREE_DEPTH and not e.name.startswith("."):
                walk(Path(e.path), depth + 1)

    walk(root, 1)
    return entries


def _find_audio_files(root: Path) -> list[Path]:
    found: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        try:
            with os.scandir(d) as it:
                children = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return
        for e in children:
            if len(found) >= AUDIO_MAX_FILES:
                return
            try:
                if e.is_dir(follow_symlinks=False):
                    if depth < AUDIO_SCAN_DEPTH and not e.name.startswith("."):
                        walk(Path(e.path), depth + 1)
                elif (
                    e.is_file(follow_symlinks=False)
                    and not e.name.startswith(".")
                    and Path(e.name).suffix.lower() in AUDIO_EXTENSIONS
                ):
                    found.append(Path(e.path))
            except OSError:
                continue

    walk(root, 1)
    return found


def read_bext_fallback(path: Path) -> dict | None:
    """Minimal read-only scan of a RIFF/WAVE file for the BWF ``bext`` chunk (used if ``ingest.bwf`` is missing)."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
                return None
            for _ in range(64):  # chunks before the data chunk; bext sits near the start
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
                if cid == b"bext":
                    body = f.read(min(size, 602))
                    if len(body) < 338:
                        return None

                    def text(b: bytes) -> str:
                        return b.split(b"\0", 1)[0].decode("ascii", "replace").strip()

                    return {
                        "description": text(body[0:256]),
                        "originator": text(body[256:288]),
                        "originator_reference": text(body[288:320]),
                        "origination_date": text(body[320:330]),
                        "origination_time": text(body[330:338]),
                        "time_reference": struct.unpack("<Q", body[338:346])[0] if len(body) >= 346 else None,
                    }
                if cid == b"data":
                    return None
                f.seek(size + (size & 1), os.SEEK_CUR)
    except OSError:
        return None
    return None


def _read_bext(path: Path) -> dict | None:
    try:
        from voicevault.ingest import bwf  # written by another owner; may not exist yet

        value = bwf.read_bext(path)
    except (ImportError, AttributeError, NotImplementedError):
        return read_bext_fallback(path)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    if value is None or isinstance(value, dict):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            k: (v if isinstance(v, str | int | float | bool | type(None)) else str(v))
            for k, v in dataclasses.asdict(value).items()
        }
    return {"value": str(value)}


def _file_info(volume: Path, path: Path) -> dict:
    from voicevault import audio

    info: dict[str, Any] = {"path": str(path.relative_to(volume))}
    try:
        st = path.stat()
        info["size"] = st.st_size
        info["mtime"] = st.st_mtime
    except OSError as e:
        info["error"] = str(e)
        return info
    try:
        info["ffprobe"] = dataclasses.asdict(audio.probe(path))
    except Exception as e:  # noqa: BLE001 - missing ffprobe, unreadable file, ...
        info["ffprobe"] = {"error": f"{type(e).__name__}: {e}"}
    info["bext"] = _read_bext(path) if path.suffix.lower() in {".wav", ".bwf"} else None
    return info


def probe_volume(path: Path) -> dict:
    mounts = _mount_table()
    entry: dict[str, Any] = {"name": path.name, "path": str(path), "fs": (mounts.get(str(path)) or {}).get("fs")}
    try:
        usage = shutil.disk_usage(path)
        entry["total_bytes"], entry["free_bytes"] = usage.total, usage.free
    except OSError as e:
        entry["error"] = str(e)
    entry["tree"] = _tree(path)
    files = _find_audio_files(path)
    entry["audio_file_count"] = len(files)
    entry["audio_files"] = [_file_info(path, f) for f in files[:PROBE_FILE_COUNT]]
    return entry


# --- public API ------------------------------------------------------------------------------


def probe_devices(cfg: Config) -> dict:
    """Collect everything ``device probe`` shows. Never raises; failures go to ``errors``."""
    result: dict[str, Any] = {
        "generated_at": now_iso(),
        "volumes": [],
        "audio_inputs": [],
        "audio_devices": [],
        "usb_devices": [],
        "bluetooth": [],
        "errors": [],
        "wanted_input_devices": list(cfg.input.live.devices),
    }

    def guarded(key: str, fn: Any) -> None:
        try:
            result[key] = fn()
        except Exception as e:  # noqa: BLE001
            result["errors"].append(f"{key}: {type(e).__name__}: {e}")

    def volumes() -> list[dict]:
        out = []
        for v in list_volumes():
            try:
                out.append(probe_volume(v))
            except Exception as e:  # noqa: BLE001
                out.append({"name": v.name, "path": str(v), "error": f"{type(e).__name__}: {e}"})
        return out

    guarded("volumes", volumes)
    guarded("audio_inputs", audio_inputs)
    guarded("audio_devices", lambda: parse_audio_devices(system_profiler_json("SPAudioDataType")))
    guarded("usb_devices", usb_devices)
    guarded("bluetooth", bluetooth_devices)
    return result


# --- profile template ------------------------------------------------------------------------


def _q(value: Any) -> str:
    """YAML-safe double-quoted scalar."""
    return json.dumps(str(value), ensure_ascii=False)


def _filename_regex(name: str) -> str:
    """``DJI_20261127_103000.WAV`` -> ``DJI_\\d{8}_\\d{6}\\.WAV`` (digits generalised, rest escaped)."""
    parts = re.split(r"(\d+)", name)
    return "".join(rf"\d{{{len(p)}}}" if p.isdigit() else re.escape(p) for p in parts if p)


def profile_template(probe: dict) -> str:
    """YAML device profile shaped like requirements §13.3, filled with what ``probe`` found.

    Anything not observed is written as ``"<要確認>"`` so it is obvious what still needs checking.
    """
    vol = next((v for v in probe.get("volumes", []) if v.get("audio_files")), None)
    first = (vol or {}).get("audio_files", [None])[0] if vol else None
    vol_regex = f"^{re.escape(vol['name'])}$" if vol else PLACEHOLDER
    glob = PLACEHOLDER
    ts_source, ts_regex = "filename", PLACEHOLDER
    if first:
        rel = Path(first["path"])
        parent = rel.parent.as_posix()
        glob = (f"{parent}/" if parent != "." else "") + f"*{rel.suffix}"
        ts_regex = _filename_regex(rel.name)
        bext = first.get("bext") or {}
        if isinstance(bext, dict) and bext.get("origination_date"):
            ts_source = "bext"

    rx = next(
        (d for d in probe.get("audio_inputs", []) if "wireless mic rx" in str(d.get("name", "")).lower()),
        None,
    )
    usb = next((d for d in probe.get("usb_devices", []) if d.get("usb_id") == DJI_RECEIVER_USB_ID), None) or next(
        (d for d in probe.get("usb_devices", []) if d.get("is_dji")), None
    )
    usb_id = usb["usb_id"] if usb and usb.get("usb_id") else DJI_RECEIVER_USB_ID
    name_regex = f"^{re.escape(rx['name'])}$" if rx else "^Wireless Mic Rx$"
    sr = int(rx["default_samplerate"]) if rx and rx.get("default_samplerate") else 48000
    channels = int(rx["max_input_channels"]) if rx else 2
    bt = next(
        (
            b
            for b in probe.get("bluetooth", [])
            if b.get("connected") and re.search(r"dji|mic", str(b.get("name", "")), re.I)
        ),
        None,
    )
    bt_regex = f"^{re.escape(bt['name'])}$" if bt else PLACEHOLDER
    vendor = f"0x{usb['vendor_id']}" if usb and usb.get("vendor_id") else "0x2ca3"
    product = f"0x{usb['product_id']}" if usb and usb.get("product_id") else "0x4011"

    return "\n".join(
        [
            "# Generated by `voicevault device probe --profile`. Check every value that says 要確認.",
            "id: dji-mic-mini-2s-tx",
            "name: DJI Mic Mini 2S（トランスミッター）",
            "storage:                      # TXをUSB接続したときのストレージ",
            f"  volume_name_regex: {_q(vol_regex)}",
            f"  glob: {_q(glob)}",
            "  timestamp:",
            f"    source: {ts_source}          # filename | bext",
            f"    regex: {_q(ts_regex)}",
            "  prefer_variant: orig        # NCを適用していない版があれば優先する",
            "audio_input:                  # ライブ録音・自動録音で使う入力デバイス",
            "  receiver:",
            f"    name_regex: {_q(name_regex)}",
            f"    usb_id: {_q(usb_id)}",
            f"    format: {{ sample_rate: {sr}, channels: {channels}, sample_type: float32 }}",
            "    auto_record_trigger: digital_zero",
            "  bluetooth:",
            f"    name_regex: {_q(bt_regex)}",
            "    auto_record_trigger: device_presence",
            "merge:",
            "  max_gap_seconds: 2",
            "usb_control:                  # 実験的機能",
            f"  vendor_id: {vendor}",
            f"  product_id: {product}",
            "  interface: 6",
            "",
        ]
    )
