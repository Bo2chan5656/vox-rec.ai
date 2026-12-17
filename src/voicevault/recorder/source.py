"""Audio input backends for the recorder service (owner: A; design §7).

A *backend* finds input devices and opens *streams*; a stream is pulled with
``read(timeout)``, which returns ``(block, t)`` (``float32`` array of shape ``(frames, channels)``
and the block's start time on the backend's clock), :data:`DISCONNECTED`, or ``None`` (nothing yet).

- :class:`SoundDeviceBackend`: PortAudio via ``sounddevice``. ``InputStream`` callback → queue →
  the service thread. A watchdog reports :data:`DISCONNECTED` when no callback arrived for
  :data:`WATCHDOG_SECONDS`. The device list is refreshed (``sd._terminate(); sd._initialize()``)
  only while no stream is open. ffmpeg is never used for capture (it drops samples).
- :class:`FakeBackend`: scripted blocks of tone / digital zero / different channels / absence,
  on a virtual :class:`FakeClock`, for tests. Never touches the microphone.

``VOICEVAULT_RECORDER_FAKE`` (test hook): when set to a JSON script such as
``[["tone", 2], ["zero", 1]]``, :func:`make_backend` returns a :class:`FakeBackend` instead of the
real one, so a ``rec serve`` subprocess can be tested without a microphone.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from voicevault.recorder.autorecord import DEVICE_PRESENCE, DIGITAL_ZERO, Trigger

log = logging.getLogger("voicevault.recorder")

WATCHDOG_SECONDS = 2.0
MAX_CHANNELS = 2
ENV_FAKE = "VOICEVAULT_RECORDER_FAKE"
RECEIVER_NAME_RE = re.compile(r"^Wireless Mic Rx$")


def mono() -> float:
    """Monotonic seconds that keep counting while the Mac sleeps.

    ``time.monotonic()`` is ``mach_absolute_time()`` on macOS and stops during sleep, which would
    hide a lid-close interruption from the gap/grace logic. ``CLOCK_MONOTONIC`` includes sleep.
    """
    return time.clock_gettime(time.CLOCK_MONOTONIC)


class _Disconnected:
    def __repr__(self) -> str:
        return "DISCONNECTED"


DISCONNECTED: Any = _Disconnected()


@dataclass(frozen=True)
class DeviceInfo:
    index: int | str
    name: str
    channels: int  # channels we open (max input channels, capped at MAX_CHANNELS)
    sample_rate: int


def resolve_trigger(configured: str, device_name: str) -> Trigger:
    """``auto`` → ``digital_zero`` for the DJI receiver (``^Wireless Mic Rx$``), else ``device_presence``."""
    if configured in (DIGITAL_ZERO, DEVICE_PRESENCE):
        return configured  # type: ignore[return-value]
    return DIGITAL_ZERO if RECEIVER_NAME_RE.match(device_name) else DEVICE_PRESENCE


def match_device(devices: list[dict], patterns: list[str]) -> DeviceInfo | None:
    """First input device whose name contains a pattern (case-insensitive). Patterns are tried in order."""
    inputs = [d for d in devices if int(d.get("max_input_channels", 0) or 0) > 0]
    for pat in patterns:
        needle = pat.casefold()
        for d in inputs:
            name = str(d.get("name", ""))
            if needle in name.casefold():
                return DeviceInfo(
                    index=d.get("index", name),
                    name=name,
                    channels=min(int(d["max_input_channels"]), MAX_CHANNELS),
                    sample_rate=int(round(float(d.get("default_samplerate") or 48000))),
                )
    return None


class Clock(Protocol):
    def now(self) -> float: ...
    def wait(self, q: queue.Queue, timeout: float) -> Any: ...


class RealClock:
    """:func:`mono`; ``wait`` blocks on the queue for up to ``timeout`` seconds."""

    def now(self) -> float:
        return mono()

    def wait(self, q: queue.Queue, timeout: float) -> Any:
        try:
            return q.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None


class FakeClock:
    """Virtual clock: waiting advances virtual time instantly (with a tiny real sleep)."""

    def __init__(self, start: float = 1000.0):
        self.t = start
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self.t

    def advance(self, dt: float) -> None:
        with self._lock:
            self.t += dt

    def wait(self, q: queue.Queue, timeout: float) -> Any:
        try:
            return q.get(timeout=min(max(timeout, 0.0), 0.005))
        except queue.Empty:
            self.advance(max(timeout, 0.0))
            return None


class Stream(Protocol):
    device: DeviceInfo

    def read(self, timeout: float) -> Any: ...
    def close(self) -> None: ...


class Backend(Protocol):
    clock: Clock

    def find(self, patterns: list[str]) -> DeviceInfo | None: ...
    def open(self, device: DeviceInfo, block_frames: int) -> Stream: ...
    def permission(self) -> str: ...


# --- sounddevice --------------------------------------------------------------------------------


class SoundDeviceStream:
    def __init__(self, sd: Any, device: DeviceInfo, block_frames: int, on_close: Any = None):
        self.device = device
        self._on_close = on_close
        self._sr = device.sample_rate
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._last_cb = mono()
        self._finished = False
        self._overflows = 0
        self._stream = sd.InputStream(
            device=device.index,
            samplerate=device.sample_rate,
            channels=device.channels,
            dtype="float32",
            blocksize=block_frames,
            callback=self._callback,
            finished_callback=self._on_finished,
        )
        self._stream.start()
        self._last_cb = mono()

    def _callback(self, indata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        now = mono()
        self._last_cb = now
        if status:
            self._overflows += 1
        self._q.put((indata.copy(), now - frames / self._sr))

    def _on_finished(self) -> None:
        self._finished = True

    def read(self, timeout: float) -> Any:
        try:
            item = self._q.get(timeout=timeout)
        except queue.Empty:
            if self._finished or mono() - self._last_cb > WATCHDOG_SECONDS:
                return DISCONNECTED
            return None
        if self._overflows:
            log.warning("input status flags reported %d time(s) (overflow?)", self._overflows)
            self._overflows = 0
        return item

    def close(self) -> None:
        for fn in (self._stream.abort, self._stream.close):
            try:
                fn(ignore_errors=True)
            except Exception as e:  # noqa: BLE001
                log.warning("closing the input stream failed: %s", e)
        if self._on_close is not None:
            self._on_close()
            self._on_close = None


class SoundDeviceBackend:
    """Real input through PortAudio. Opening a stream accesses the microphone."""

    def __init__(self) -> None:
        import sounddevice as sd  # lazy: initialises PortAudio

        self._sd = sd
        self.clock: Clock = RealClock()
        self._open_streams = 0

    def refresh(self) -> None:
        """Re-enumerate devices (PortAudio caches the list). Only while no stream is open."""
        if self._open_streams:
            return
        try:
            self._sd._terminate()
            self._sd._initialize()
        except Exception as e:  # noqa: BLE001 - private API; keep the cached list
            log.debug("device refresh failed: %s", e)

    def list_devices(self) -> list[dict]:
        try:
            return [dict(d) for d in self._sd.query_devices()]
        except Exception as e:  # noqa: BLE001
            log.warning("query_devices failed: %s", e)
            return []

    def find(self, patterns: list[str]) -> DeviceInfo | None:
        self.refresh()
        return match_device(self.list_devices(), patterns)

    def open(self, device: DeviceInfo, block_frames: int) -> Stream:
        stream = SoundDeviceStream(self._sd, device, block_frames, on_close=self._closed_one)
        self._open_streams += 1
        return stream

    def _closed_one(self) -> None:
        self._open_streams = max(0, self._open_streams - 1)

    def permission(self) -> str:
        from voicevault import system

        status = system.mic_permission_status()
        if status == "not_determined":
            status = system.request_mic_permission()
        return status


# --- fake ------------------------------------------------------------------------------------------


class FakeBackend:
    """Scripted input for tests.

    ``script`` items are ``(kind, seconds)``:

    - ``tone``: identical channels, -12 dBFS sine (TX on)
    - ``zero``: digital zero (TX off)
    - ``stereo``: different content per channel (two TXs)
    - ``gone``: the stream reports DISCONNECTED and the device is absent for ``seconds`` (virtual)
    - ``sleep``: the clock jumps by ``seconds`` without blocks or errors (the Mac slept)

    After the script, ``after="hold"`` delivers nothing (the virtual clock stands still);
    ``"tone"``/``"zero"`` keep delivering that kind forever. ``pace`` is a real sleep per block.
    """

    def __init__(
        self,
        script: list[tuple[str, float]] | None = None,
        *,
        device_name: str = "Wireless Mic Rx",
        sample_rate: int = 8000,
        channels: int = 2,
        after: str = "hold",
        pace: float = 0.0,
        clock: FakeClock | None = None,
        permission: str = "authorized",
    ):
        self.script: list[tuple[str, float]] = [(str(k), float(s)) for k, s in (script or [])]
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.channels = channels
        self.after = after
        self.pace = pace
        self.clock = clock or FakeClock()
        self._permission = permission
        self._pos = 0  # index into script
        self._left = self.script[0][1] if self.script else 0.0  # seconds left in the current item
        self._gone_until: float | None = None
        self.opened = 0
        self.lock = threading.Lock()

    def permission(self) -> str:
        return self._permission

    def _advance_item(self) -> None:
        self._pos += 1
        self._left = self.script[self._pos][1] if self._pos < len(self.script) else 0.0

    def present(self) -> bool:
        if self._gone_until is not None:
            if self.clock.now() < self._gone_until - 1e-9:
                return False
            self._gone_until = None
        return True

    def find(self, patterns: list[str]) -> DeviceInfo | None:
        with self.lock:
            if not self.present():
                return None
        dev = {
            "index": 0,
            "name": self.device_name,
            "max_input_channels": self.channels,
            "default_samplerate": self.sample_rate,
        }
        return match_device([dev], patterns)

    def open(self, device: DeviceInfo, block_frames: int) -> Stream:
        with self.lock:
            if not self.present():
                raise OSError("fake device is gone")
            self.opened += 1
        return _FakeStream(self, device, block_frames)

    def _make(self, kind: str, frames: int) -> np.ndarray:
        if kind == "zero":
            return np.zeros((frames, self.channels), dtype=np.float32)
        t = np.arange(frames, dtype=np.float64) / self.sample_rate
        a = 0.25 * np.sin(2 * np.pi * 440.0 * t)
        if kind == "stereo" and self.channels > 1:
            b = 0.25 * np.sin(2 * np.pi * 660.0 * t)
            cols = [a, b] + [a] * (self.channels - 2)
            return np.stack(cols, axis=1).astype(np.float32)
        return np.repeat(a[:, None], self.channels, axis=1).astype(np.float32)

    def next_item(self, block_frames: int) -> Any:
        """Next block / DISCONNECTED / None (script exhausted with after=hold)."""
        with self.lock:
            return self.next_item_locked(block_frames)

    def next_item_locked(self, block_frames: int) -> Any:
        """Like :meth:`next_item`; the caller holds ``self.lock``."""
        while self._pos < len(self.script) and self._left <= 1e-9:
            self._advance_item()
        if self._pos >= len(self.script):
            if self.after == "hold":
                return None
            kind, seconds = self.after, float("inf")
        else:
            kind, seconds = self.script[self._pos][0], self._left
        if kind == "gone":
            self._gone_until = self.clock.now() + seconds
            self._left = 0.0
            return DISCONNECTED
        if kind == "sleep":
            self.clock.advance(seconds)
            self._left = 0.0
            return self.next_item_locked(block_frames)
        frames = block_frames
        if seconds != float("inf"):
            frames = max(1, min(block_frames, round(seconds * self.sample_rate)))
        block = self._make(kind, frames)
        t = self.clock.now()
        self.clock.advance(frames / self.sample_rate)
        if self._pos < len(self.script):
            self._left -= frames / self.sample_rate
        return block, t


class _FakeStream:
    def __init__(self, backend: FakeBackend, device: DeviceInfo, block_frames: int):
        self.device = device
        self._b = backend
        self._frames = block_frames
        self._closed = False

    def read(self, timeout: float) -> Any:
        if self._closed:
            return DISCONNECTED
        if self._b.pace:
            time.sleep(self._b.pace)
        item = self._b.next_item(self._frames)
        if item is None:
            time.sleep(min(timeout, 0.01))
        elif item is DISCONNECTED:
            self._closed = True
        return item

    def close(self) -> None:
        self._closed = True


def make_backend() -> Backend:
    """The real backend, or a FakeBackend when ``VOICEVAULT_RECORDER_FAKE`` holds a JSON script."""
    raw = os.environ.get(ENV_FAKE)
    if raw:
        spec = json.loads(raw)
        if isinstance(spec, dict):
            script = spec.pop("script", [])
            return FakeBackend([tuple(x) for x in script], **spec)
        return FakeBackend([tuple(x) for x in spec])
    return SoundDeviceBackend()
