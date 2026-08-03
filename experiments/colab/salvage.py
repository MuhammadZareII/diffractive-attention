#!/usr/bin/env python
"""Rebuild results from checkpoints after a run was cut short.

    python salvage.py --results <dir>

A stage writes data.csv and summary.json only when it FINISHES. If it is cut
short -- Colab disconnect, OOM, a budget guard, a stopped process -- every
completed fit is still on disk in checkpoint.jsonl, but there is no table to
read. This turns those checkpoints into the normal outputs, marked honestly as
partial, so a truncated run still yields usable results.

It never invents anything. Rows come only from completed fits, and the summary
records exactly how many there were and that the stage did not finish.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1lib import contract, runner  # noqa: E402


def salvage_dir(d: Path, verbose: bool = True) -> dict | None:
    ck = d / "checkpoint.jsonl"
    if not ck.exists():
        return None
    rows = []
    torn = 0
    with ck.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                torn += 1          # last line of a hard kill; expected
    if not rows:
        return None

    finished = (d / "summary.json").exists()
    try:
        rows = runner.add_residual_fractions(rows)
    except Exception:
        pass

    df = pd.DataFrame(rows)
    out = d / ("data.csv" if not finished else "data_salvaged.csv")
    df.to_csv(out, index=False, encoding="utf-8")

    gap = {}
    try:
        gap = runner.headline_gap(rows)
    except Exception as e:
        gap = {"status": "not_run", "not_run_reason": f"could not compute: {e}"}

    summary = {
        "experiment": f"salvaged_{d.name}",
        "status": "partial" if not finished else "ran",
        "salvaged_from_checkpoint": True,
        "stage_finished": finished,
        "n_completed_fits": len(rows),
        "n_torn_lines": torn,
        "warning": ("Rebuilt from checkpoints after the stage did not finish. "
                    "These are the fits that completed, nothing more. Any grid "
                    "cell absent here was never run -- it is not a zero."),
        "headline_S4_minus_S3": gap,
        "provenance": contract.provenance(),
    }
    sp = d / ("summary.json" if not finished else "summary_salvaged.json")
    sp.write_text(json.dumps(summary, indent=1, default=contract._jsonable),
                  encoding="utf-8")

    if verbose:
        tag = "" if not finished else " (stage had finished; wrote *_salvaged)"
        print(f"  {d.name}: {len(rows)} fits -> {out.name}{tag}"
              + (f"  [{torn} torn line(s) skipped]" if torn else ""))
        if "student" in df:
            for (t, s), g in df.groupby(["teacher", "student"], dropna=False):
                best = g["vnme"].min()
                print(f"      {str(t):5s} {str(s):7s} n={len(g):3d}  "
                      f"best VNME {best:.6f}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    args = ap.parse_args(argv)

    root = Path(args.results)
    found = 0
    for d in sorted(root.glob("*/")):
        if salvage_dir(d) is not None:
            found += 1
    if not found:
        print(f"  no checkpoints under {root} -- nothing to salvage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
