"""The pure auto-record state machine (design §7, REC-04/05)."""

from __future__ import annotations

import numpy as np
import pytest

from voicevault.recorder.autorecord import (
    DEVICE_PRESENCE,
    DIGITAL_ZERO,
    AutoParams,
    AutoRecorder,
    CommandError,
    Discard,
    MachineState,
    Pause,
    Resume,
    Start,
    Stop,
    Suspend,
    Write,
)

SR = 1000
BLK = 100  # 0.1 s blocks
DT = BLK / SR


def tone(n: int = BLK) -> np.ndarray:
    return np.full((n, 2), 0.1, dtype=np.float32)


def zero(n: int = BLK) -> np.ndarray:
    return np.zeros((n, 2), dtype=np.float32)


class Driver:
    def __init__(self, machine: AutoRecorder, t: float = 0.0):
        self.m = machine
        self.i = 0  # block counter; t = t0 + i * DT avoids float drift
        self.t0 = t
        self.events: list = []

    @property
    def t(self) -> float:
        return self.t0 + self.i * DT

    def feed(self, kind: str, seconds: float) -> list:
        out: list = []
        for _ in range(round(seconds / DT)):
            out += self.m.feed(tone() if kind == "tone" else zero(), self.t)
            self.i += 1
        self.events += out
        return out

    def idle(self, seconds: float) -> list:
        """Time passes without blocks (device gone): only ticks."""
        out: list = []
        for _ in range(round(seconds / DT)):
            self.i += 1
            out += self.m.tick(self.t)
        self.events += out
        return out

    def do(self, fn, *args) -> list:
        out = fn(self.t, *args)
        self.events += out
        return out


def make(
    trigger: str = DIGITAL_ZERO, *, auto: bool = True, min_session: float = 5.0, grace: float = 10.0, preroll=3.0, **kw
) -> AutoRecorder:
    params = AutoParams(
        trigger=trigger,  # type: ignore[arg-type]
        zero_seconds=kw.get("zero_seconds", 1.0),
        on_confirm_seconds=kw.get("on_confirm_seconds", 0.2),
        preroll_seconds=preroll,
        min_session_seconds=min_session,
        reconnect_grace_seconds=grace,
    )
    m = AutoRecorder(params, sample_rate=SR, auto_enabled=auto)
    m.set_input(trigger=trigger, sample_rate=SR)  # type: ignore[arg-type]
    return m


def of(events: list, cls: type) -> list:
    return [e for e in events if isinstance(e, cls)]


def written_frames(events: list) -> int:
    n = sum(len(e.data) for e in of(events, Write))
    n += sum(len(b) for e in of(events, Start) for b in e.preroll)
    return n


# --- auto start -----------------------------------------------------------------------------------


def test_waits_while_zero_then_starts_after_confirm_with_trimmed_preroll():
    m = make()
    d = Driver(m)
    assert d.feed("zero", 5) == []
    assert m.state is MachineState.waiting
    first_tone_t = d.t
    assert d.feed("tone", 0.1) == []  # 0.1 s < on_confirm 0.2 s
    ev = d.feed("tone", 0.1)
    assert len(ev) == 1 and isinstance(ev[0], Start)
    start = ev[0]
    assert start.kind == "auto"
    assert start.t == pytest.approx(first_tone_t)
    assert len(start.preroll) == 2  # leading zero blocks (TX off) are not part of the preroll
    assert all(b.any() for b in start.preroll)
    assert m.state is MachineState.recording and m.kind == "auto"
    assert m.audio_s == pytest.approx(0.2)


def test_short_glitches_do_not_start():
    m = make()
    d = Driver(m)
    for _ in range(5):
        d.feed("zero", 0.5)
        d.feed("tone", 0.1)
    assert of(d.events, Start) == []
    assert m.state is MachineState.waiting


def test_preroll_keeps_audio_before_detection():
    # slow confirm (1 s) with a 0.5 s preroll: the preroll holds the last 0.5 s
    m = make(on_confirm_seconds=1.0, preroll=0.5)
    d = Driver(m)
    d.feed("zero", 2)
    ev = d.feed("tone", 1.0)
    start = of(ev, Start)[0]
    assert sum(len(b) for b in start.preroll) == 500
    assert start.t == pytest.approx(d.t - 0.5)


def test_tx_already_on_at_startup_records():
    m = make()
    d = Driver(m)
    ev = d.feed("tone", 0.2)
    assert of(ev, Start)


def test_device_presence_starts_on_first_block():
    m = make(DEVICE_PRESENCE)
    d = Driver(m)
    ev = d.feed("zero", 0.1)  # content does not matter for device_presence
    assert len(of(ev, Start)) == 1 and len(of(ev, Start)[0].preroll) == 1


# --- suspension, gaps, grace -------------------------------------------------------------------------


def test_short_zero_runs_are_written_long_ones_suspend_and_resume_with_gap():
    m = make(min_session=0)
    d = Driver(m)
    d.feed("tone", 2)  # starts after 0.2 s; preroll covers the first 0.2 s
    before = written_frames(d.events)
    assert before == 2000

    ev = d.feed("zero", 0.5)  # shorter than zero_seconds: held
    assert of(ev, Write) == []
    ev = d.feed("tone", 0.3)
    assert written_frames(ev) == 800  # 0.5 s of held zeros + 0.3 s tone
    assert m.state is MachineState.recording

    zero_start = d.t
    ev = d.feed("zero", 1.0)
    sus = of(ev, Suspend)
    assert len(sus) == 1 and sus[0].t == pytest.approx(zero_start) and sus[0].reason == "tx_off"
    assert of(ev, Write) == []  # TX-off zeros are dropped, not written
    assert m.state is MachineState.suspended

    d.feed("zero", 3)
    back = d.t
    assert d.feed("tone", 0.1) == []  # not confirmed yet
    ev = d.feed("tone", 0.1)
    res = of(ev, Resume)
    assert len(res) == 1
    assert res[0].t == pytest.approx(back)
    assert res[0].gap_s == pytest.approx(back - zero_start)  # 4 s gap
    assert written_frames(ev) == 200  # the confirming blocks are not lost
    assert m.state is MachineState.recording
    assert m.audio_s == pytest.approx(2.0 + 0.8 + 0.2)


def test_grace_expiry_stops_at_gap_start_and_rearms():
    m = make(min_session=1, grace=10)
    d = Driver(m)
    d.feed("tone", 3)
    off = d.t
    d.feed("zero", 9.9)
    assert of(d.events, Stop) == []
    ev = d.feed("zero", 0.2)
    stops = of(ev, Stop)
    assert len(stops) == 1 and stops[0].reason == "grace_expired" and stops[0].t == pytest.approx(off)
    assert m.state is MachineState.waiting and m.armed and not m.recording
    ev = d.feed("tone", 0.2)
    assert of(ev, Start)


def test_reconnect_after_disconnect_within_grace_device_presence():
    m = make(DEVICE_PRESENCE, min_session=0)
    d = Driver(m)
    d.feed("tone", 2)
    last_end = d.t
    ev = d.do(m.disconnected)
    assert of(ev, Suspend)[0].t == pytest.approx(last_end)
    assert of(ev, Suspend)[0].reason == "disconnected"
    d.idle(5)
    assert m.state is MachineState.suspended
    back = d.t
    ev = d.feed("tone", 0.1)
    res = of(ev, Resume)
    assert res and res[0].gap_s == pytest.approx(back - last_end)
    assert written_frames(ev) == 100


def test_disconnect_grace_expiry_with_ticks_only():
    m = make(DEVICE_PRESENCE, min_session=0, grace=3)
    d = Driver(m)
    d.feed("tone", 1)
    d.do(m.disconnected)
    ev = d.idle(3.1)
    assert len(of(ev, Stop)) == 1 and of(ev, Stop)[0].reason == "grace_expired"
    assert m.state is MachineState.waiting


def test_receiver_unplugged_needs_signal_confirm_after_replug():
    m = make(DIGITAL_ZERO, min_session=0)
    d = Driver(m)
    d.feed("tone", 1)
    d.do(m.disconnected)
    d.idle(2)
    m.set_input(trigger=DIGITAL_ZERO, sample_rate=SR)
    assert d.feed("zero", 1) == []  # receiver back, TX still off
    ev = d.feed("tone", 0.2)
    assert of(ev, Resume)


# --- discard -----------------------------------------------------------------------------------------


def test_short_auto_recording_is_discarded():
    m = make(min_session=5, grace=2)
    d = Driver(m)
    d.feed("tone", 3)
    ev = d.feed("zero", 3.5)
    dis = of(ev, Discard)
    assert len(dis) == 1 and dis[0].audio_s == pytest.approx(3.0)
    assert of(ev, Stop) == []


def test_manual_recording_writes_zeros_and_is_never_discarded():
    m = make(auto=False, min_session=60)
    d = Driver(m)
    d.feed("zero", 0.3)
    assert m.state is MachineState.idle
    ev = d.do(m.start_manual)
    assert of(ev, Start)[0].kind == "manual"
    d.feed("tone", 1)
    d.feed("zero", 3)  # TX off: a manual recording keeps writing
    assert of(d.events, Suspend) == []
    ev = d.do(m.stop)
    assert of(ev, Stop) and not of(ev, Discard)
    assert written_frames(d.events) == 4000
    assert m.state is MachineState.idle


# --- OFF→ON rule after a manual stop ---------------------------------------------------------------


def test_manual_stop_with_tx_on_requires_off_then_on():
    m = make(min_session=0)
    d = Driver(m)
    d.feed("tone", 1)
    assert m.recording
    d.do(m.stop)
    assert not m.armed
    d.feed("tone", 5)
    assert len(of(d.events, Start)) == 1  # no immediate restart while the TX stays on
    d.feed("zero", 0.5)
    d.feed("tone", 1)  # zero run too short to count as OFF
    assert len(of(d.events, Start)) == 1
    d.feed("zero", 1.0)
    assert m.armed
    ev = d.feed("tone", 0.2)
    assert len(of(ev, Start)) == 1


def test_stop_while_tx_off_stays_armed():
    m = make(min_session=0)
    d = Driver(m)
    d.feed("zero", 1)
    d.do(m.start_manual)
    d.feed("zero", 2)
    d.do(m.stop)
    assert m.armed
    assert of(d.feed("tone", 0.2), Start)


def test_held_zeros_are_written_on_stop():
    m = make(min_session=0)
    d = Driver(m)
    d.feed("tone", 1)
    d.feed("zero", 0.5)
    ev = d.do(m.stop)
    assert written_frames(ev) == 500
    assert isinstance(ev[-1], Stop)


# --- pause / resume ----------------------------------------------------------------------------------


def test_pause_resume_records_gap_and_drops_paused_audio():
    m = make(min_session=0)
    d = Driver(m)
    d.feed("tone", 1)
    paused_at = d.t
    ev = d.do(m.pause)
    assert of(ev, Pause)[0].t == pytest.approx(paused_at)
    assert m.state is MachineState.paused
    ev = d.feed("tone", 2)
    assert of(ev, Write) == []
    assert d.do(m.resume) == []
    assert m.state is MachineState.recording
    resume_t = d.t
    ev = d.feed("tone", 0.1)
    res = of(ev, Resume)
    assert res and res[0].gap_s == pytest.approx(resume_t - paused_at)
    assert written_frames(ev) == 100
    assert m.audio_s == pytest.approx(1.1)


def test_pause_while_waiting_suppresses_auto_start_until_resume():
    m = make()
    d = Driver(m)
    d.feed("zero", 1)
    d.do(m.pause)
    assert m.state is MachineState.paused and not m.recording
    d.feed("tone", 3)
    assert of(d.events, Start) == []
    d.do(m.resume)
    assert m.state is MachineState.waiting
    resumed = d.t
    ev = d.feed("tone", 0.1)
    start = of(ev, Start)[0]
    assert start.t == pytest.approx(resumed)  # nothing captured during the pause is kept
    assert len(start.preroll) == 1


def test_tx_off_past_grace_while_paused_finishes_recording():
    m = make(min_session=0, grace=5)
    d = Driver(m)
    d.feed("tone", 2)
    paused_at = d.t
    d.do(m.pause)
    d.feed("tone", 1)
    d.feed("zero", 4.9)  # OFF after 1 s; grace counts from the start of the zero run
    assert m.recording
    ev = d.feed("zero", 0.2)
    stops = of(ev, Stop)
    assert len(stops) == 1 and stops[0].reason == "grace_expired"
    assert stops[0].t == pytest.approx(paused_at)


def test_tx_off_and_back_while_paused_stays_paused():
    m = make(min_session=0, grace=5)
    d = Driver(m)
    d.feed("tone", 2)
    d.do(m.pause)
    d.feed("zero", 3)
    d.feed("tone", 1)
    d.feed("tone", 10)
    assert m.state is MachineState.paused and m.recording
    assert of(d.events, Stop) == []


def test_resume_while_tx_off_goes_to_suspended_and_continues_later():
    m = make(min_session=0, grace=30)
    d = Driver(m)
    d.feed("tone", 2)
    paused_at = d.t
    d.do(m.pause)
    d.feed("zero", 2)
    ev = d.do(m.resume)
    assert of(ev, Suspend) and m.state is MachineState.suspended
    back = d.t
    ev = d.feed("tone", 0.2)
    res = of(ev, Resume)
    assert res and res[0].gap_s == pytest.approx(back - paused_at)


def test_disconnect_while_paused_then_grace_expiry():
    m = make(DEVICE_PRESENCE, min_session=0, grace=2)
    d = Driver(m)
    d.feed("tone", 1)
    d.do(m.pause)
    d.do(m.disconnected)
    ev = d.idle(2.1)
    assert of(ev, Stop)


def test_shutdown_finishes_current_recording():
    m = make(min_session=0)
    d = Driver(m)
    assert d.do(m.shutdown) == []
    d.feed("tone", 1)
    ev = d.do(m.shutdown)
    assert of(ev, Stop)[0].reason == "shutdown"


def test_shutdown_discards_short_auto_recording():
    m = make(min_session=30)
    d = Driver(m)
    d.feed("tone", 1)
    assert of(d.do(m.shutdown), Discard)


# --- command errors ------------------------------------------------------------------------------------


def test_command_errors():
    m = make(auto=False)
    with pytest.raises(CommandError):
        m.stop(0.0)
    with pytest.raises(CommandError):
        m.pause(0.0)
    with pytest.raises(CommandError):
        m.resume(0.0)
    m.start_manual(0.0)
    with pytest.raises(CommandError):
        m.start_manual(0.1)
    m.pause(0.2)
    assert m.pause(0.3) == []  # pausing twice is harmless

    disconnected = AutoRecorder(AutoParams(), sample_rate=SR, auto_enabled=False)
    with pytest.raises(CommandError):
        disconnected.start_manual(0.0)


def test_manual_start_drops_blocks_captured_before_the_command():
    m = make(auto=False)
    d = Driver(m)
    d.feed("tone", 0.5)
    d.i -= 3  # the service still has 3 queued blocks from before the command
    d.events.clear()
    m.start_manual(d.t + 0.3)
    d.feed("tone", 0.5)
    assert written_frames(d.events) == 200


# --- time jumps (Mac slept with the stream open) -----------------------------------------------------


def test_time_jump_within_grace_is_a_gap():
    m = make(min_session=0, grace=10)
    d = Driver(m)
    d.feed("tone", 2)
    last_end = d.t
    d.i += 50  # 5 s without blocks and without an error
    back = d.t
    ev = d.feed("tone", 0.2)
    sus = of(ev, Suspend)
    assert sus and sus[0].t == pytest.approx(last_end) and sus[0].reason == "disconnected"
    res = of(ev, Resume)
    assert res and res[0].gap_s == pytest.approx(back - last_end)
    assert of(ev, Stop) == []


def test_time_jump_beyond_grace_finishes_and_starts_anew():
    m = make(min_session=0, grace=10)
    d = Driver(m)
    d.feed("tone", 2)
    last_end = d.t
    d.i += 150  # 15 s
    ev = d.feed("tone", 0.2)
    assert [type(e) for e in ev if not isinstance(e, Write)] == [Suspend, Stop, Start]
    assert of(ev, Stop)[0].t == pytest.approx(last_end)
