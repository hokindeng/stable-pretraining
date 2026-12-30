"""Time every recipe on one chip and write the numbers that ``launch.py`` plans with.

    python pilot.py --data /data/in100 --out /data/pilot --accelerator neuron --devices 4

Each method trains for ``--steps`` steps on real images, then is evaluated on a few
images. ``pilot.json`` gets one row per method; ``measured.json`` maps each working
method to its estimated seconds for ``--epochs`` epochs, evaluations not included.
Methods already in ``pilot.json`` are skipped, so the command can be repeated.
"""

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from recipes import RECIPES

TRAIN_IMAGES = 126_689
#: One per input layout first, so that a broken layout shows up early.
FIRST = "SimCLR MAE DINO LeJEPA CMC EquiMod IWM PCL JEM SwAV iBOT DIET LocalDIM".split()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--accelerator", default="neuron")
    p.add_argument("--devices", type=int, default=4)
    p.add_argument("--workers", type=int, default=3, help="per device")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--epochs", type=int, default=400, help="of the real run")
    p.add_argument("--methods", nargs="*")
    p.add_argument("--timeout", type=int, default=2400, help="seconds per method")
    p.add_argument("--synthetic", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = out / ("pilot-synthetic.json" if a.synthetic else "pilot.json")
    rows = json.loads(report.read_text()) if report.exists() else {}
    tag = "-synthetic" if a.synthetic else ""
    for method in a.methods or FIRST + [m for m in RECIPES if m not in FIRST]:
        if rows.get(method, {}).get("ok"):
            continue
        command = [sys.executable, str(Path(__file__).parent / "train.py"), method]
        command += ["--data", a.data, "--out", a.out, f"--tag={tag}", "--epochs", "1"]
        command += ["--steps-per-epoch", str(a.steps), "--warmup-epochs", "0.1"]
        command += ["--accelerator", a.accelerator, "--devices", str(a.devices)]
        command += ["--workers", str(a.workers), "--final-per-class", "10"]
        command += ["--synthetic"] if a.synthetic else []
        if RECIPES[method].needs:
            command += ["--stage1", str(out / f"{RECIPES[method].needs}-s0{tag}")]
        start, log = time.time(), out / f"{method}{tag}.log"
        with open(log, "w") as f:
            run = subprocess.Popen(command, stdout=f, stderr=f, start_new_session=True)
            try:
                code = run.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                code = "timeout"
            # the other ranks are children: none may outlive the run and keep its cores
            with contextlib.suppress(ProcessLookupError):
                os.killpg(run.pid, signal.SIGKILL)
            run.wait()
        folder = out / f"{method}-s0{tag}"
        row = {"ok": (folder / "result.json").exists(), "code": code}
        row["wall_seconds"] = round(time.time() - start)
        if (folder / "curve.jsonl").exists():
            last = json.loads(open(folder / "curve.jsonl").readlines()[-1])
            speed = last.get("images_per_second")
            row.update(loss=last["loss"], images_per_second=speed)
            if speed:
                row["hours"] = round(TRAIN_IMAGES * a.epochs / speed / 3600, 1)
        rows[method] = row
        report.write_text(json.dumps(rows, indent=1))
        print(method, json.dumps(row), flush=True)
    good = {m: r["hours"] * 3600 for m, r in rows.items() if r.get("hours")}
    if not a.synthetic:
        (out / "measured.json").write_text(json.dumps(good, indent=1))
    hours = sum(good.values()) / 3600
    print(
        f"{len(good)}/{len(rows)} timed, {hours:.0f} chip-hours, longest "
        f"{max(good.values(), default=0) / 3600:.1f} h"
    )


if __name__ == "__main__":
    main()
