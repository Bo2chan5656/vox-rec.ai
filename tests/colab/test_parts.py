"""colab.parts: planning the upload parts and encoding / uploading them once per VM."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest
import soundfile as sf

from voicevault.colab import parts as P
from voicevault.system import which

needs_ffmpeg = pytest.mark.skipif(which("ffmpeg") is None, reason="ffmpeg not installed")


# --- plan_parts -----------------------------------------------------------------------------------


def check_plan(plan: list[tuple[int, int]], total: int, part_ms: int) -> None:
    assert plan[0][0] == 0 and plan[-1][1] == total
    for (_a, b), (c, _d) in zip(plan, plan[1:], strict=False):
        assert b == c  # contiguous, no gaps or overlaps
    for i, (a, b) in enumerate(plan):
        assert 0 < b - a <= part_ms
        if i < len(plan) - 1:
            assert b - a >= part_ms // 2


def test_short_and_empty() -> None:
    assert P.plan_parts(0, [], 1000) == []
    assert P.plan_parts(500, [(0, 500)], 1000) == [(0, 500)]
    assert P.plan_parts(1000, [], 1000) == [(0, 1000)]
    with pytest.raises(ValueError):
        P.plan_parts(1000, [], 0)


def test_cut_in_the_middle_of_the_longest_silence() -> None:
    # target 10 s; silences before it: 3-4 s (outside the window), 6-6.4 s, 7-9 s (longest)
    speech = [(0, 3000), (4000, 6000), (6400, 7000), (9000, 12000)]
    assert P.plan_parts(12_000, speech, 10_000) == [(0, 8000), (8000, 12_000)]


def test_silence_is_clipped_to_the_window() -> None:
    # one long silence 2-11 s: only 5-10 s is inside the window -> cut at 7.5 s
    assert P.plan_parts(15_000, [(0, 2000), (11_000, 15_000)], 10_000)[0] == (0, 7500)


def test_hard_cut_without_silence() -> None:
    assert P.plan_parts(25_000, [(0, 25_000)], 10_000) == [(0, 10_000), (10_000, 20_000), (20_000, 25_000)]


def test_no_speech_at_all_cuts_in_the_window() -> None:
    plan = P.plan_parts(30_000, [], 10_000)
    check_plan(plan, 30_000, 10_000)


def test_unsorted_overlapping_ranges_are_accepted() -> None:
    plan = P.plan_parts(20_000, [(9000, 12_000), (0, 2000), (1500, 5500), (-100, 10), (19_000, 25_000)], 10_000)
    check_plan(plan, 20_000, 10_000)
    assert plan[0] == (0, 7250)  # middle of the silence 5.5-9 s


@pytest.mark.parametrize("seed", range(40))
def test_random_plans_are_valid(seed: int) -> None:
    rng = random.Random(seed)
    total = rng.randint(1, 3_000_000)
    part_ms = rng.choice([1000, 7000, 60_000, 600_000])
    speech = []
    t = rng.randint(0, 5000)
    while t < total:
        e = t + rng.randint(100, 30_000)
        speech.append((t, e))
        t = e + rng.randint(0, 8000)
    plan = P.plan_parts(total, speech, part_ms)
    check_plan(plan, total, part_ms)
    assert plan == P.plan_parts(total, list(reversed(speech)), part_ms)  # deterministic
    quiet = P.silences(total, speech)
    for _a, cut in plan[:-1]:
        # a cut is in silence whenever the second half of its part had any
        in_silence = any(s <= cut <= e for s, e in quiet)
        start = max(a for a, _b in plan if a < cut)
        window_has_silence = any(min(e, start + part_ms) > max(s, start + part_ms // 2) for s, e in quiet)
        assert in_silence or not window_has_silence


# --- ensure_parts ---------------------------------------------------------------------------------


@needs_ffmpeg
def test_parts_are_sample_exact_flac(preprocessed_session, colab_ctx, colab_vm, cfg) -> None:
    cfg.colab.part_minutes = 0.1  # 6 s parts
    s = preprocessed_session(20.0)
    ctx = colab_ctx(s, colab_vm)
    progress: list[float] = []
    parts = P.ensure_parts(ctx, colab_vm, progress=progress.append)
    assert len(parts) >= 3 and progress[-1] == 1.0
    assert [p["path"] for p in parts] == [f"{s.id}/part_{i:04d}.flac" for i in range(len(parts))]
    offsets = [p["offset_ms"] for p in parts]
    assert offsets[0] == 0 and all(p["duration_ms"] <= 6000 for p in parts)
    assert [a + p["duration_ms"] for a, p in zip(offsets, parts, strict=True)][:-1] == offsets[1:]

    audio, sr = sf.read(str(ctx.work_dir() / "audio16k.wav"), dtype="int16")
    pieces = []
    for p in parts:
        local = ctx.work_dir() / "colab" / p["path"].split("/")[1]
        info = sf.info(str(local))
        assert (info.format, info.samplerate, info.channels) == ("FLAC", 16000, 1)
        assert info.frames == p["duration_ms"] * 16
        data, _ = sf.read(str(local), dtype="int16")
        pieces.append(data)
        assert (colab_vm.root / p["path"]).read_bytes() == local.read_bytes()  # uploaded as is
    assert np.array_equal(np.concatenate(pieces), audio)

    # speechlike bursts are 500-2000, 3000-4500, 5500-7000 ms ...: the first cut is in the 4500-5500 pause
    assert offsets[1] == 5000


@needs_ffmpeg
def test_upload_once_per_vm_with_audit(preprocessed_session, colab_ctx, make_colab_vm, repo, cfg) -> None:
    cfg.colab.part_minutes = 0.1
    s = preprocessed_session(14.0)
    vm1 = make_colab_vm()
    ctx = colab_ctx(s, vm1)
    parts = P.ensure_parts(ctx, vm1)
    n = len(parts)
    assert [u["kind"] for u in vm1.uploads] == ["audio"] * n
    rows = [r for r in repo.list_audit(session_id=s.id) if r["kind"] == "audio"]
    assert len(rows) == n
    assert all(r["destination"] == f"colab:{vm1.name}" and r["sha256"] and r["bytes"] > 0 for r in rows)

    # same VM: nothing is sent again; the local FLAC files are reused (not re-encoded)
    flac = ctx.work_dir() / "colab" / "part_0000.flac"
    before = flac.stat().st_mtime_ns
    assert P.ensure_parts(ctx, vm1) == parts
    assert len(vm1.uploads) == n and flac.stat().st_mtime_ns == before

    # a new VM gets the parts again, still without re-encoding
    vm2 = make_colab_vm()
    assert P.ensure_parts(colab_ctx(s, vm2), vm2) == parts
    assert len(vm2.uploads) == n and flac.stat().st_mtime_ns == before


@needs_ffmpeg
def test_new_preprocess_re_encodes_and_re_uploads(preprocessed_session, colab_ctx, colab_vm, make_wav, cfg) -> None:
    cfg.colab.part_minutes = 0.1
    s = preprocessed_session(14.0)
    ctx = colab_ctx(s, colab_vm)
    first = P.ensure_parts(ctx, colab_vm)
    n = len(colab_vm.uploads)
    audio = ctx.work_dir() / "audio16k.wav"
    make_wav(audio, 8.0, sr=16000, kind="speechlike", subtype="PCM_16")  # preprocess ran again (shorter)
    st = audio.stat()
    os.utime(audio, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    second = P.ensure_parts(ctx, colab_vm)
    assert second != first and len(colab_vm.uploads) == n + len(second)
    assert sorted(p.name for p in (ctx.work_dir() / "colab").glob("part_*.flac")) == [
        f"part_{i:04d}.flac" for i in range(len(second))
    ]


def test_missing_audio_is_a_clear_error(colab_ctx, colab_vm, repo, paths, make_session) -> None:
    s = make_session(repo, paths, seconds=5.0)
    with pytest.raises(FileNotFoundError, match="前処理"):
        P.ensure_parts(colab_ctx(s, colab_vm), colab_vm)
