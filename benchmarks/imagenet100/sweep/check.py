"""Run every recipe end to end on a few images: train, evaluate, checkpoint, resume.

    python check.py --data <small folder from data.py --limit-per-class> --out DIR [--shard 0/4]

Each method trains 2 epochs of 2 steps, is stopped after the first, and resumes; its checkpoint is then removed. A
line per method says ``ok`` or gives the error. Accuracies mean nothing here.
"""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import train
from recipes import RECIPES


def run(method, a, stage1):
    common = [method, "--data", a.data, "--out", a.out, "--epochs", "2"]
    common += ["--steps-per-epoch", "2", "--batch-size", str(a.batch_size)]
    common += ["--workers", "0", "--eval-every", "1", "--eval-per-class", "1"]
    common += ["--eval-batch", "50", "--warmup-epochs", "0.5"]
    common += ["--checkpoint-every", "1"]
    common += ["--accelerator", a.accelerator, "--precision", a.precision]
    if RECIPES[method].needs:
        common += ["--stage1", str(stage1)]
    folder = Path(a.out) / f"{method}-s0"
    shutil.rmtree(folder, ignore_errors=True)  # only this script's own output folder
    train.main([*common, "--max-steps", "2"])
    if not (folder / "last.ckpt").exists():
        raise RuntimeError("no checkpoint after the first epoch")
    train.main(common)
    rows = [json.loads(line) for line in open(folder / "curve.jsonl")]
    result = json.loads((folder / "result.json").read_text())
    if [r["step"] for r in rows][-1] != 4 or rows[-1]["epoch"] != 2:
        raise RuntimeError(f"did not resume at step 2: {rows}")
    if "top1" not in result:
        raise RuntimeError("features are not finite")
    shutil.rmtree(folder / "spt", ignore_errors=True)
    if method != "MAE":  # kept for --stage1
        (folder / "last.ckpt").unlink()
    return [r["loss"] for r in rows], sorted(k for k in result if k.endswith("/top1"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="*")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accelerator", default="cpu")
    p.add_argument("--precision", default="32-true")
    p.add_argument("--stage1", help="finished MAE folder")
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    for method in (a.methods or sorted(RECIPES))[i::n]:
        start = time.time()
        try:
            losses, features = run(method, a, a.stage1)
            line = {"method": method, "ok": True, "loss": losses, "features": features}
        except (Exception, SystemExit) as error:
            traceback.print_exc()
            line = {"method": method, "ok": False, "error": repr(error)[:400]}
        line["seconds"] = round(time.time() - start)
        with open(Path(a.out) / f"check-{i}of{n}.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
