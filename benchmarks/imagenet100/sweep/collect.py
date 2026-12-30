"""Turn finished runs into ``RESULTS`` rows and the data of the by-year figure.

python collect.py RUNS_DIR --out table.md --json results.json
"""

import argparse
import json
import re
from pathlib import Path


def load(root):
    rows = []
    for path in sorted(Path(root).glob("*/result.json")):
        row = json.loads(path.read_text())
        year = re.search(r"(19|20)\d\d", row.get("paper") or "")
        row["year"] = int(year.group()) if year else None
        curve = [json.loads(x) for x in open(path.parent / "curve.jsonl")]
        # a resumed run may repeat epochs: keep the last entry of each
        by_epoch = {r["epoch"]: r for r in curve}
        row["curve"] = [
            (e, r["knn"], r["top1"]) for e, r in sorted(by_epoch.items()) if "top1" in r
        ]
        rows.append(row)
    return sorted(rows, key=lambda r: -r.get("top1", 0))


def table(rows):
    lines = [
        "| Method | Year | Linear top-1 | top-5 | k-NN | Feature | Epochs | Note |",
        "|---|--:|--:|--:|--:|---|--:|---|",
    ]
    for r in rows:
        accuracy = [f"{r[k]:.1f}" if k in r else "—" for k in ("top1", "top5", "knn")]
        lines.append(
            f"| [{r['name']}]({r['url']}) | {r['year'] or '—'} | "
            + " | ".join(accuracy)
            + f" | {r.get('feature', '—')} | {r['epochs']} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs")
    p.add_argument("--out", default="table.md")
    p.add_argument("--json", default="results.json")
    a = p.parse_args()
    rows = load(a.runs)
    Path(a.out).write_text(table(rows))
    Path(a.json).write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} finished runs -> {a.out}, {a.json}")


if __name__ == "__main__":
    main()
