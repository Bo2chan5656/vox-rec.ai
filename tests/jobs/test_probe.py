from __future__ import annotations

import os
import struct
from pathlib import Path

from ruamel.yaml import YAML

from voicevault import probe


def _yaml(text: str) -> dict:
    return YAML(typ="safe").load(text)


def make_bwf(path: Path, *, description="DJI test", date="2026-11-27", time_="10:30:00") -> Path:
    """A tiny RIFF/WAVE file with a ``bext`` chunk before ``fmt`` (enough for the header scan)."""
    bext = bytearray(602)
    bext[0 : len(description)] = description.encode()
    bext[256:262] = b"DJI Tx"
    bext[320:330] = date.encode()
    bext[330:338] = time_.encode()
    bext[338:346] = struct.pack("<Q", 48000 * 5)
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    data = b"\x00\x00" * 480
    body = b"WAVE" + b"bext" + struct.pack("<I", len(bext)) + bytes(bext)
    body += b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


SAMPLE_USB = {
    "SPUSBDataType": [
        {
            "_name": "USB31Bus",
            "_items": [
                {
                    "_name": "Wireless Mic Rx",
                    "vendor_id": "0x2ca3",
                    "product_id": "0x4011",
                    "manufacturer": "DJI",
                    "serial_num": "ABC",
                    "_items": [{"_name": "inner hub device", "vendor_id": "apple_vendor_id", "product_id": "0x1234"}],
                },
                {"_name": "Other", "vendor_id": "0x05ac  (Apple Inc.)", "product_id": "0x8600"},
            ],
        }
    ]
}


def test_parse_usb_devices_finds_dji_receiver():
    devs = probe.parse_usb_devices(SAMPLE_USB)
    rx = next(d for d in devs if d["name"] == "Wireless Mic Rx")
    assert rx["usb_id"] == "2ca3:4011" and rx["is_dji"] is True and rx["manufacturer"] == "DJI"
    other = next(d for d in devs if d["name"] == "Other")
    assert other["vendor_id"] == "05ac" and other["is_dji"] is False
    assert any(d["name"] == "inner hub device" and d["vendor_id"] is None for d in devs)
    assert probe.parse_usb_devices(None) == [] and probe.parse_usb_devices({"SPUSBDataType": []}) == []


def test_parse_bluetooth_and_audio():
    bt = probe.parse_bluetooth(
        {
            "SPBluetoothDataType": [
                {
                    "device_connected": [
                        {"DJI Mic Mini": {"device_minorType": "Headset", "device_vendorID": "0x2CA3"}}
                    ],
                    "device_not_connected": [{"Old Mouse": {"device_minorType": "Mouse"}}],
                }
            ]
        }
    )
    assert [(b["name"], b["connected"], b["vendor_id"]) for b in bt] == [
        ("DJI Mic Mini", True, "2ca3"),
        ("Old Mouse", False, None),
    ]
    audio = probe.parse_audio_devices(
        {
            "SPAudioDataType": [
                {
                    "_items": [
                        {
                            "_name": "Wireless Mic Rx",
                            "coreaudio_device_input": 2,
                            "coreaudio_device_srate": 48000,
                            "coreaudio_device_transport": "coreaudio_device_type_usb",
                            "coreaudio_default_audio_input_device": "spaudio_yes",
                        }
                    ]
                }
            ]
        }
    )
    assert audio[0]["transport"] == "usb" and audio[0]["input_channels"] == 2 and audio[0]["default_input"] is True


def test_read_bext_fallback(tmp_path):
    f = make_bwf(tmp_path / "a.wav")
    bext = probe.read_bext_fallback(f)
    assert bext["description"] == "DJI test" and bext["originator"] == "DJI Tx"
    assert bext["origination_date"] == "2026-11-27" and bext["origination_time"] == "10:30:00"
    assert bext["time_reference"] == 240000
    plain = tmp_path / "plain.wav"
    plain.write_bytes(b"not a riff file at all")
    assert probe.read_bext_fallback(plain) is None


def test_probe_volume_is_read_only_and_reports_files(tmp_path, monkeypatch):
    vol = tmp_path / "DJI_TX"
    (vol / "DJI_AUDIO" / "2026-11").mkdir(parents=True)
    make_bwf(vol / "DJI_AUDIO" / "2026-11" / "DJI_20261127_103000.WAV")
    (vol / "notes.txt").write_text("x")
    (vol / ".Spotlight-V100").mkdir()
    (vol / ".Spotlight-V100" / "hidden.wav").write_bytes(b"x")

    def snapshot():
        return sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in vol.rglob("*"))

    before = snapshot()
    info = probe.probe_volume(vol)
    assert snapshot() == before

    assert info["name"] == "DJI_TX" and info["total_bytes"] > 0 and info["free_bytes"] > 0
    paths = [e["path"] for e in info["tree"]]
    assert "DJI_AUDIO/" in paths and "DJI_AUDIO/2026-11/DJI_20261127_103000.WAV" in paths
    assert ".Spotlight-V100/" in paths and ".Spotlight-V100/hidden.wav" not in paths
    assert info["audio_file_count"] == 1
    f = info["audio_files"][0]
    assert f["path"] == "DJI_AUDIO/2026-11/DJI_20261127_103000.WAV" and f["size"] > 0
    assert f["bext"]["origination_date"] == "2026-11-27"
    assert "ffprobe" in f  # either the parsed info or {"error": ...} when ffprobe is unavailable


def test_probe_volume_limits_probed_files(tmp_path):
    vol = tmp_path / "V"
    vol.mkdir()
    for i in range(9):
        make_bwf(vol / f"f{i}.wav")
    info = probe.probe_volume(vol)
    assert info["audio_file_count"] == 9 and len(info["audio_files"]) == probe.PROBE_FILE_COUNT


def test_bwf_module_is_used_when_available(tmp_path, monkeypatch):
    import sys
    import types

    mod = types.ModuleType("voicevault.ingest.bwf")
    mod.read_bext = lambda p: {"originator": "from-bwf"}
    monkeypatch.setitem(sys.modules, "voicevault.ingest.bwf", mod)
    monkeypatch.setattr("voicevault.ingest.bwf", mod, raising=False)
    f = make_bwf(tmp_path / "a.wav")
    assert probe._read_bext(f) == {"originator": "from-bwf"}


def test_list_volumes_skips_boot_volume_and_system_volumes(tmp_path, monkeypatch):
    vols = tmp_path / "Volumes"
    vols.mkdir()
    (vols / "TX").mkdir()
    (vols / "Recovery").mkdir()
    (vols / "Macintosh HD").symlink_to("/")
    monkeypatch.setattr(
        probe,
        "_mount_table",
        lambda: {str(vols / "Recovery"): {"device": "d", "fs": "apfs", "options": ["local", "nobrowse"]}},
    )
    assert [p.name for p in probe.list_volumes(vols)] == ["TX"]
    assert probe.list_volumes(tmp_path / "missing") == []


def test_probe_devices_collects_sections_and_survives_errors(cfg, tmp_path, monkeypatch):
    vol = tmp_path / "TX"
    vol.mkdir()
    make_bwf(vol / "a.wav")
    monkeypatch.setattr(probe, "list_volumes", lambda: [vol])
    monkeypatch.setattr(
        probe,
        "audio_inputs",
        lambda: [{"index": 0, "name": "Wireless Mic Rx", "max_input_channels": 2, "default_samplerate": 48000.0}],
    )
    monkeypatch.setattr(
        probe, "system_profiler_json", lambda t, timeout=25: SAMPLE_USB if t == "SPUSBDataType" else None
    )

    def boom():
        raise RuntimeError("bt unavailable")

    monkeypatch.setattr(probe, "bluetooth_devices", boom)
    result = probe.probe_devices(cfg)
    assert [v["name"] for v in result["volumes"]] == ["TX"]
    assert result["audio_inputs"][0]["name"] == "Wireless Mic Rx"
    assert any(d["usb_id"] == "2ca3:4011" for d in result["usb_devices"])
    assert result["bluetooth"] == [] and any("bluetooth" in e for e in result["errors"])
    assert result["wanted_input_devices"] == ["Wireless Mic Rx"]


def test_profile_template_filled_from_probe():
    result = {
        "volumes": [
            {
                "name": "DJI MIC",
                "audio_files": [
                    {"path": "DJI_AUDIO/DJI_20261127_103000.WAV", "bext": {"origination_date": "2026-11-27"}}
                ],
            }
        ],
        "audio_inputs": [{"name": "Wireless Mic Rx", "max_input_channels": 2, "default_samplerate": 48000.0}],
        "usb_devices": [{"usb_id": "2ca3:4011", "vendor_id": "2ca3", "product_id": "4011", "is_dji": True}],
        "bluetooth": [{"name": "DJI Mic Mini 2S", "connected": True}],
    }
    text = probe.profile_template(result)
    doc = _yaml(text)
    assert doc["id"] == "dji-mic-mini-2s-tx"
    assert doc["storage"]["volume_name_regex"] == "^DJI\\ MIC$"
    assert doc["storage"]["glob"] == "DJI_AUDIO/*.WAV"
    assert doc["storage"]["timestamp"]["source"] == "bext"
    import re

    assert re.fullmatch(doc["storage"]["timestamp"]["regex"], "DJI_20270101_235959.WAV")
    rx = doc["audio_input"]["receiver"]
    assert rx["name_regex"] == "^Wireless\\ Mic\\ Rx$" and rx["usb_id"] == "2ca3:4011"
    assert rx["format"] == {"sample_rate": 48000, "channels": 2, "sample_type": "float32"}
    assert rx["auto_record_trigger"] == "digital_zero"
    assert doc["audio_input"]["bluetooth"]["name_regex"] == "^DJI\\ Mic\\ Mini\\ 2S$"
    assert doc["usb_control"] == {"vendor_id": 0x2CA3, "product_id": 0x4011, "interface": 6}
    assert doc["merge"]["max_gap_seconds"] == 2
    assert "<要確認>" not in text


def test_profile_template_marks_unknowns():
    text = probe.profile_template({"volumes": [], "audio_inputs": [], "usb_devices": [], "bluetooth": []})
    doc = _yaml(text)
    assert doc["storage"]["volume_name_regex"] == "<要確認>" and doc["storage"]["glob"] == "<要確認>"
    assert doc["audio_input"]["receiver"]["usb_id"] == "2ca3:4011"  # confirmed value kept as default
    assert text.count("<要確認>") >= 4
    assert os.linesep in text
