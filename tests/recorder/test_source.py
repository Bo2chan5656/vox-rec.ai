"""Device matching, trigger resolution and the fake backend. The real-device test is ``hardware``."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from voicevault.recorder.source import (
    DISCONNECTED,
    ENV_FAKE,
    FakeBackend,
    SoundDeviceBackend,
    make_backend,
    match_device,
    resolve_trigger,
)

DEVICES = [
    {"index": 0, "name": "MacBook Airのマイク", "max_input_channels": 1, "default_samplerate": 48000.0},
    {"index": 1, "name": "MacBook Airのスピーカー", "max_input_channels": 0, "default_samplerate": 48000.0},
    {"index": 2, "name": "Wireless Mic Rx", "max_input_channels": 2, "default_samplerate": 48000.0},
    {"index": 3, "name": "Big Interface", "max_input_channels": 8, "default_samplerate": 44100.0},
]


def test_match_device_substring_case_insensitive_in_pattern_order():
    dev = match_device(DEVICES, ["wireless mic", "MacBook"])
    assert dev is not None and dev.index == 2 and dev.name == "Wireless Mic Rx"
    assert dev.channels == 2 and dev.sample_rate == 48000
    assert match_device(DEVICES, ["MacBook", "Wireless"]).index == 0
    assert match_device(DEVICES, ["スピーカー"]) is None  # output-only devices are ignored
    assert match_device(DEVICES, ["Big"]).channels == 2  # capped
    assert match_device(DEVICES, []) is None


def test_resolve_trigger():
    assert resolve_trigger("auto", "Wireless Mic Rx") == "digital_zero"
    assert resolve_trigger("auto", "Wireless Mic Rx 2") == "device_presence"
    assert resolve_trigger("auto", "DJI Mic Mini 2S") == "device_presence"
    assert resolve_trigger("device_presence", "Wireless Mic Rx") == "device_presence"
    assert resolve_trigger("digital_zero", "Anything") == "digital_zero"


def test_fake_backend_script():
    b = FakeBackend([("tone", 0.25), ("zero", 0.1), ("stereo", 0.1), ("gone", 1.0), ("tone", 0.1)], sample_rate=1000)
    dev = b.find(["Wireless"])
    s = b.open(dev, 100)
    t0 = b.clock.now()
    blocks = [s.read(0.1) for _ in range(4)]
    assert [len(x[0]) for x in blocks] == [100, 100, 50, 100]
    assert blocks[0][1] == t0 and blocks[1][1] == pytest.approx(t0 + 0.1)
    assert blocks[0][0].any() and np.array_equal(blocks[0][0][:, 0], blocks[0][0][:, 1])
    assert not blocks[3][0].any()  # the zero item
    st, _ = s.read(0.1)
    assert not np.array_equal(st[:, 0], st[:, 1])
    assert s.read(0.1) is DISCONNECTED
    assert s.read(0.1) is DISCONNECTED  # a dead stream stays dead
    assert b.find(["Wireless"]) is None
    with pytest.raises(OSError):
        b.open(dev, 100)
    b.clock.advance(1.0)
    s2 = b.open(b.find(["Wireless"]), 100)
    assert len(s2.read(0.1)[0]) == 100
    start = time.monotonic()
    assert s2.read(0.05) is None  # after=hold
    assert time.monotonic() - start < 1


def test_fake_backend_after_mode_keeps_going():
    b = FakeBackend([], after="zero", sample_rate=1000)
    s = b.open(b.find(["Wireless"]), 100)
    for _ in range(5):
        block, _t = s.read(0.1)
        assert block.shape == (100, 2) and not block.any()


def test_make_backend_env_hook(monkeypatch):
    monkeypatch.setenv(ENV_FAKE, json.dumps({"script": [["tone", 1]], "device_name": "X Mic"}))
    b = make_backend()
    assert isinstance(b, FakeBackend) and b.device_name == "X Mic" and b.script == [("tone", 1.0)]
    monkeypatch.setenv(ENV_FAKE, json.dumps([["zero", 2]]))
    assert make_backend().script == [("zero", 2.0)]


def test_real_backend_device_list_is_read_only():
    """Enumerates devices (PortAudio refresh) without opening any stream."""
    b = SoundDeviceBackend()
    assert b.find(["no such device 1f2e3d"]) is None
    assert isinstance(b.list_devices(), list)


@pytest.mark.hardware
def test_real_receiver_capture():
    """Needs the DJI receiver plugged in and the microphone permission (opens the microphone)."""
    b = SoundDeviceBackend()
    dev = b.find(["Wireless Mic Rx"])
    if dev is None:
        pytest.skip("Wireless Mic Rx is not connected")
    stream = b.open(dev, round(dev.sample_rate * 0.1))
    try:
        got = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            item = stream.read(0.2)
            assert item is not DISCONNECTED
            if item is not None:
                got.append(item)
    finally:
        stream.close()
    assert sum(len(b) for b, _ in got) >= dev.sample_rate * 2.5
    ts = [t for _, t in got]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
