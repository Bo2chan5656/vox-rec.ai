"""A real runner process for the stop tests: ``python stop_helper.py <mode> <marker_dir>``.

Runs ``runner.run_pending`` against the data dir in the environment (the tests' tmp dir) with fake
steps: every step returns at once except ``transcribe``, which blocks according to ``mode``:

- ``sleep``: writes ``started`` and sleeps (SIGTERM interrupts it)
- ``subprocess``: ``subprocess.run`` of a child that writes its pid to ``child_pid`` and sleeps
- ``stubborn``: blocks SIGTERM (like a long C call that never returns to Python), writes ``started``
  and sleeps; only SIGKILL ends it. Also leaves ``run/colab.json`` behind, like a rented VM.

The blocking step calls ``ctx.colab()`` when it runs on Colab; the pool is a fake that writes
``pool_get`` / ``pool_closed``. At the end ``report.json`` holds the RunReport.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from voicevault import system
from voicevault.config import load_config
from voicevault.jobs import runner
from voicevault.models import Step
from voicevault.paths import Paths
from voicevault.pipeline import registry

CHILD = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)"


def main() -> None:
    mode, markers = sys.argv[1], Path(sys.argv[2])
    cfg = load_config()
    paths = Paths.from_config(cfg)

    class FakePool:
        def get(self):  # noqa: ANN202
            (markers / "pool_get").write_text("1")
            return SimpleNamespace(name="vv-test-1", accelerator="T4")

        def close(self) -> None:
            (markers / "pool_closed").write_text("1")

    def get_step(step, location="local"):  # noqa: ANN001, ANN202
        step = Step(step)

        def run(ctx) -> None:  # noqa: ANN001
            if step is not Step.transcribe:
                return
            if location == "colab":
                ctx.colab()
            if mode == "subprocess":
                subprocess.run([sys.executable, "-c", CHILD, str(markers / "child_pid")], check=False)
                return
            if mode == "stubborn":
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
                (paths.run / "colab.json").write_text(json.dumps({"name": "vv-test-1", "pid": os.getpid()}))
            (markers / "started").write_text(str(os.getpid()))
            time.sleep(60)

        return run

    registry.get_step = get_step
    runner._make_colab_pool = lambda cfg, paths: FakePool()
    system.prevent_sleep = contextlib.nullcontext
    report = runner.run_pending(cfg, ignore_conditions=True)  # no real power / idle checks
    (markers / "report.json").write_text(json.dumps(asdict(report)))


if __name__ == "__main__":
    main()
