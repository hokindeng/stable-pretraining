"""Run a list of methods on one machine, one Trainium chip (or GPU) per method.

    python launch.py --data /data/in100 --out /data/runs --accelerator neuron --slots 16 \
        --machine 0/2 --sync s3://bucket/prefix -- --epochs 400

Longest jobs start first. A method that starts from another one (SALT and MIMRefiner
need MAE) waits for it and runs on the same machine. A failed run is retried once and
resumes from its checkpoint. ``--sync`` copies the run folders to S3 every 15 minutes;
on a new machine, copy them back first and give the same command to continue.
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

from data import TRAIN_TRANSFORMS
from recipes import RECIPES

CORES_PER_CHIP = 4


def cost(method, measured):
    """Relative duration: measured seconds if known, else encoder crops per image."""
    layout = RECIPES[method].views
    full = 2 if layout.startswith("crops") or layout == "jem" else None
    crops = TRAIN_TRANSFORMS[layout][1]
    pixels = crops if full is None else full + (crops - full) * (96 / 224) ** 2
    return measured.get(method, pixels)


def assign(methods, machines, measured):
    """Split methods over machines, longest first, keeping dependencies together."""
    groups = {}
    for m in methods:
        groups.setdefault(RECIPES[m].needs or m, []).append(m)
    loads, plan = [0.0] * machines, [[] for _ in range(machines)]
    ordered = sorted(groups.values(), key=lambda g: -sum(cost(m, measured) for m in g))
    for group in ordered:
        i = loads.index(min(loads))
        plan[i] += group
        loads[i] += sum(cost(m, measured) for m in group)
    return [sorted(p, key=lambda m: -cost(m, measured)) for p in plan]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--accelerator", default="neuron", choices=["neuron", "gpu", "cpu"])
    p.add_argument("--slots", type=int, default=16, help="chips on this machine")
    p.add_argument("--machine", default="0/1", help="index/count")
    p.add_argument("--methods", nargs="*")
    p.add_argument("--measured", help="JSON file {method: seconds} from a pilot")
    p.add_argument("--sync", help="s3:// prefix")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("train_args", nargs="*", help="after --, passed to train.py")
    a = p.parse_args()
    index, count = map(int, a.machine.split("/"))
    measured = json.loads(Path(a.measured).read_text()) if a.measured else {}
    queue = assign(a.methods or list(RECIPES), count, measured)[index]
    print(f"{len(queue)} methods on machine {index}: {' '.join(queue)}", flush=True)
    if a.dry_run:
        return

    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    free, running, tries, failed = list(range(a.slots)), {}, {}, []
    # CPU cores per process: 192 / 16 chips / 4 processes = 3 on a trn2.48xlarge
    ranks = CORES_PER_CHIP if a.accelerator == "neuron" else 1
    threads = str(max(1, (os.cpu_count() or 8) // a.slots // ranks))
    last_sync = time.time()

    def folder(method):
        return out / f"{method}-s0"

    def ready(method):
        needs = RECIPES[method].needs
        return not needs or (folder(needs) / "result.json").exists()

    def start(method, slot):
        env = dict(os.environ, OMP_NUM_THREADS=threads, MASTER_PORT=str(29500 + slot))
        command = [sys.executable, str(here / "train.py"), method]
        command += ["--data", a.data, "--out", a.out, "--accelerator", a.accelerator]
        command += ["--workers", str(min(16, int(threads)))]
        if a.accelerator == "neuron":
            cores = range(slot * CORES_PER_CHIP, (slot + 1) * CORES_PER_CHIP)
            # listed one by one: ranges such as "0-3" are misread by the runtime
            env["NEURON_RT_VISIBLE_CORES"] = ",".join(map(str, cores))
            command += ["--devices", str(CORES_PER_CHIP)]
        elif a.accelerator == "gpu":
            env["CUDA_VISIBLE_DEVICES"] = str(slot)
        if RECIPES[method].needs:
            command += ["--stage1", str(folder(RECIPES[method].needs))]
        log = open(out / "logs" / f"{method}.log", "a")
        tries[method] = tries.get(method, 0) + 1
        print(f"{time.strftime('%H:%M')} start {method} on {slot}", flush=True)
        running[slot] = (
            method,
            subprocess.Popen(
                [*command, *a.train_args],
                env=env,
                stdout=log,
                stderr=log,
                start_new_session=True,
            ),
        )

    def sync():
        if a.sync:
            subprocess.run(
                ["aws", "s3", "sync", a.out, a.sync, "--exclude", "*/spt/*"]
                + ["--only-show-errors"],
                check=False,
            )

    while queue or running:
        for slot, (method, process) in list(running.items()):
            if process.poll() is None:
                continue
            # no other rank may outlive the run and keep the chip's cores
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            del running[slot]
            free.append(slot)
            done = (folder(method) / "result.json").exists()
            print(
                f"{time.strftime('%H:%M')} {'done' if done else 'FAILED'} {method}",
                flush=True,
            )
            if not done and tries[method] < 2:
                queue.insert(0, method)
            elif not done:
                failed.append(method)
        orphans = [m for m in queue if RECIPES[m].needs in failed]
        failed += orphans
        queue = [m for m in queue if m not in orphans]
        for method in [m for m in queue if ready(m)][: len(free)]:
            queue.remove(method)
            start(method, free.pop(0))
        if time.time() - last_sync > 900:
            sync()
            last_sync = time.time()
        time.sleep(10)
    sync()
    print(f"finished; failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
