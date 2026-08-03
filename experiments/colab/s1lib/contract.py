"""Output contract, stage budgets, and resumable checkpointing.

Project convention, inherited: every experiment writes data.csv + summary.json
+ figures, and anything that will be quoted in a paper must be in the CSV or
JSON. Never fabricate a number -- write "status": "not_run" with a reason.

Budgets are hard. Nothing on the laptop may exceed 30 minutes, so a stage that
would breach its budget refuses to start and prints the Colab command instead.
Every stage prints an estimate before executing and its actual wall time after;
if a measured time exceeds its budget by more than 2x, we stop and report
rather than continue.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# stage timing
# ---------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    pass


class Stage:
    """Context manager that prints an estimate, times the body, enforces 2x."""

    def __init__(self, name: str, description: str, budget_s: float | None,
                 estimate_s: float | None = None, hard: bool = True):
        self.name = name
        self.description = description
        self.budget_s = budget_s
        self.estimate_s = estimate_s
        self.hard = hard
        self.elapsed = None

    def __enter__(self):
        bar = "-" * 72
        print(f"\n{bar}\n[{self.name}] {self.description}")
        if self.budget_s is not None:
            est = f"{self.estimate_s:.0f}s" if self.estimate_s else "unknown"
            print(f"  budget {self.budget_s:.0f}s   estimate {est}")
        print(bar)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self._t0
        if exc_type is not None:
            print(f"[{self.name}] FAILED after {self.elapsed:.1f}s")
            return False
        msg = f"[{self.name}] done in {self.elapsed:.1f}s"
        if self.budget_s:
            msg += f" (budget {self.budget_s:.0f}s)"
        print(msg)
        if self.budget_s and self.elapsed > 2 * self.budget_s:
            raise BudgetExceeded(
                f"[{self.name}] took {self.elapsed:.1f}s, more than 2x its "
                f"{self.budget_s:.0f}s budget. Stopping rather than continuing. "
                f"Re-run with --profile colab, or reduce the grid.")
        return False


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------

CELL_KEYS = ("model", "layer", "head", "teacher", "student",
             "complexity", "complexity_axis", "seed", "arm")


def config_fingerprint(**parts) -> str:
    """Short hash of everything that must match for a resume to be valid."""
    import hashlib
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def cell_id(row: dict) -> str:
    return "|".join(str(row.get(k, "")) for k in CELL_KEYS)


class StaleCheckpoint(RuntimeError):
    """The checkpoint was written under a different configuration."""


class Checkpoint:
    """Append-only JSONL, one line per completed fit.

    Colab free tier disconnects without warning, so a fit that finished is
    never repeated: re-running the same command resumes.

    Resuming is only valid if the run is the SAME run. The cell key identifies
    a cell within a configuration -- (student, complexity, seed, arm) and so on
    -- and says nothing about the configuration itself, so without a fingerprint
    a checkpoint written at d_head=8 will happily replay into a d_head=4 run and
    put two different datasets in one table. That happened, and the resulting
    CSV looked entirely plausible: the resumed rows carried the old value while
    freshly-fitted neighbours carried the new one.

    So every row stores a `_config_fp`, and a mismatch refuses to resume rather
    than silently mixing. Refusing is the right default: the cost of redoing
    fits is time, the cost of a silently blended table is a wrong result.
    """

    def __init__(self, path: Path, enabled: bool = True, config_fp: str | None = None):
        self.path = Path(path)
        self.enabled = enabled
        self.config_fp = config_fp
        self.done: dict[str, dict] = {}
        if self.enabled and self.path.exists():
            stale = set()
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # torn final line from a hard disconnect
                    fp = row.get("_config_fp")
                    if config_fp is not None and fp is not None and fp != config_fp:
                        stale.add(fp)
                        continue
                    if config_fp is not None and fp is None:
                        stale.add("<no fingerprint: pre-dates this check>")
                        continue
                    self.done[cell_id(row)] = row
            if stale:
                raise StaleCheckpoint(
                    f"\n  {self.path}\n"
                    f"  was written under a different configuration:\n"
                    + "".join(f"    found    {s}\n" for s in sorted(stale))
                    + f"    expected {config_fp}\n\n"
                    f"  Resuming would mix results from two different setups into one\n"
                    f"  table. Delete that directory and re-run, or pass --no-resume.\n")

    def stamp(self, row: dict) -> dict:
        if self.config_fp is not None:
            row["_config_fp"] = self.config_fp
        return row

    def has(self, row: dict) -> bool:
        return self.enabled and cell_id(row) in self.done

    def get(self, row: dict) -> dict:
        return self.done[cell_id(row)]

    def put(self, row: dict) -> None:
        if not self.enabled:
            return
        self.stamp(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=_jsonable) + "\n")
            fh.flush()
            # fsync as well as flush: on Colab the results directory is a
            # Drive-backed FUSE mount that can hold a buffered write
            # indefinitely, and a checkpoint that is not on disk when the VM
            # dies is not a checkpoint.
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        self.done[cell_id(row)] = row

    def rows(self) -> list[dict]:
        return list(self.done.values())

    def write_partial_csv(self, min_interval_s: float = 5.0) -> None:
        """Flush everything completed so far to data_partial.csv.

        data.csv is only written when a stage finishes. If the stage dies --
        Colab disconnect, OOM, a budget guard, a stopped process -- the rows
        exist in checkpoint.jsonl but there is no table to read. This keeps a
        readable CSV on disk at all times, so a truncated run still hands back
        usable results instead of a JSONL nobody wants to parse by hand.

        Throttled, and written atomically so it is never observed half-done.
        """
        if not self.enabled or not self.done:
            return
        now = time.time()
        if now - getattr(self, "_last_csv", 0.0) < min_interval_s:
            return
        self._last_csv = now
        out = self.path.parent / "data_partial.csv"
        tmp = out.with_suffix(".csv.tmp")
        try:
            pd.DataFrame(list(self.done.values())).to_csv(
                tmp, index=False, encoding="utf-8")
            os.replace(tmp, out)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# writing results
# ---------------------------------------------------------------------------


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def provenance() -> dict:
    """Provenance was uneven in earlier rounds; record it up front this time."""
    try:
        root = Path(__file__).resolve().parents[3]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=10)
        git_commit = commit.stdout.strip() or "not_a_git_repository"
        git_dirty = bool(dirty.stdout.strip())
    except Exception:
        git_commit, git_dirty = "not_a_git_repository", None

    import scipy

    from . import backend
    return {
        # Which arithmetic produced these numbers. A run in fp32 on a GPU is
        # not interchangeable with one in fp64 on a CPU, and the CSV must say
        # which it was rather than leaving it to be inferred.
        "backend": backend.describe(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "source_sha256": source_digest(),
        "python": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
    }


def source_digest() -> str:
    """Hash of s1lib/*.py -- the anchor when git commit is unavailable
    (Colab runs record `not_a_git_repository`)."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()


def write_outputs(outdir: Path, experiment: str, rows: list[dict], summary: dict,
                  extra_frames: dict | None = None) -> dict:
    """data.csv + summary.json, plus any auxiliary frames."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    written = {}
    df = pd.DataFrame(rows)
    csv_path = outdir / "data.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    written["data.csv"] = str(csv_path)

    for name, frame in (extra_frames or {}).items():
        p = outdir / f"{name}.csv"
        pd.DataFrame(frame).to_csv(p, index=False, encoding="utf-8")
        written[f"{name}.csv"] = str(p)

    summary = {"experiment": experiment, **summary,
               "provenance": provenance(),
               "files": written,
               "n_rows": len(rows)}
    sj = outdir / "summary.json"
    sj.write_text(json.dumps(summary, indent=1, default=_jsonable), encoding="utf-8")
    written["summary.json"] = str(sj)

    print(f"\n  wrote {csv_path}  ({len(rows)} rows)")
    print(f"  wrote {sj}")
    return written


def not_run(reason: str, **fields) -> dict:
    """A row for something that did not run. Never a plausible fill."""
    return {"status": "not_run", "not_run_reason": reason, **fields}
