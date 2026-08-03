"""Live progress and health reporting, written to disk after every fit.

Two problems this solves on Colab.

1. **You cannot see a problem until hours in.** A grid that will produce
   garbage usually says so in its first few cells -- fits pinned at a ridge
   rail, every fit hitting the sweep cap, VNME worse than the mean predictor.
   Those are cheap to detect and expensive to discover at the end, so they are
   counted continuously and surfaced as flags, with a recommendation to stop
   when a threshold trips.

2. **Notebook output is not durable.** A disconnect loses the cell log even
   though the checkpoint survives. So the same status is written to
   `progress.json` (machine) and `progress.txt` (human) in the results
   directory, which on Colab is Drive. Open either from the Drive UI while the
   run is going, or after it dies, and you know exactly where it got to.

Nothing here changes a fitted value. It only observes.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# A row trips a flag when it is not trustworthy on its face.
FLAG_RULES = {
    "cap": ("als_hit_cap", lambda v: bool(v)),
    "rail": ("ridge_at_grid_edge", lambda v: bool(v)),
    "worse_than_mean": ("vnme", lambda v: v is not None and v == v and v > 1.05),
    "nan": ("vnme", lambda v: v is None or v != v),
}

# Fractions of completed cells above which the run is probably not worth
# continuing. Deliberately loose -- some flags are expected (a quadratic rung
# under parity *should* pin its ridge rail), so these catch systemic failure,
# not individual oddities.
ABORT_FRACTIONS = {"nan": 0.10, "worse_than_mean": 0.50}


def row_flags(row: dict) -> list:
    out = []
    for name, (key, test) in FLAG_RULES.items():
        if key in row:
            try:
                if test(row.get(key)):
                    out.append(name)
            except (TypeError, ValueError):
                pass
    return out


class Progress:
    """Counts cells, tracks flags, writes a durable status file after each fit."""

    def __init__(self, outdir: Path, run_label: str, total: int | None = None,
                 enabled: bool = True):
        self.outdir = Path(outdir)
        self.run_label = run_label
        self.total = total
        self.enabled = enabled
        self.done = 0
        self.t0 = time.time()
        self.flags: dict[str, int] = {k: 0 for k in FLAG_RULES}
        self.recent: list = []
        # Every cell, not just the tail. progress.txt is the only
        # readable record while a stage is mid-flight, so it should
        # show the whole table rather than a moving window.
        self.all_cells: list = []
        self.stage = ""
        self.notes: list = []
        self._last_write = 0.0
        if self.enabled:
            self.outdir.mkdir(parents=True, exist_ok=True)

    # -- lifecycle ---------------------------------------------------------

    def set_stage(self, stage: str, total: int | None = None) -> None:
        self.stage = stage
        if total is not None:
            self.total = total
        self.write(force=True)

    def note(self, text: str) -> None:
        self.notes.append(f"[{self._hms(time.time() - self.t0)}] {text}")
        self.write(force=True)

    def record(self, row: dict) -> list:
        """Count one completed fit. Returns the flags it tripped."""
        self.done += 1
        fl = row_flags(row)
        for f in fl:
            self.flags[f] += 1
        self.recent.append({
            "student": row.get("student"), "teacher": row.get("teacher"),
            "arm": row.get("arm"), "complexity": row.get("complexity"),
            "vnme": row.get("vnme"), "r2": row.get("r2"),
            "cosine": row.get("cosine"), "ridge": row.get("ridge"),
            "sweeps": row.get("als_sweeps"),
            "seconds": row.get("fit_seconds"), "flags": fl,
        })
        self.all_cells.append(self.recent[-1])
        self.recent = self.recent[-15:]
        self.write()
        return fl

    # -- health ------------------------------------------------------------

    def health(self) -> tuple[str, list]:
        """('ok'|'warn'|'stop', reasons). 'stop' means the grid is not worth
        finishing as configured."""
        reasons = []
        if self.done == 0:
            return "ok", reasons
        level = "ok"
        for name, frac in ABORT_FRACTIONS.items():
            share = self.flags.get(name, 0) / self.done
            if share > frac:
                level = "stop"
                reasons.append(
                    f"{name}: {self.flags[name]}/{self.done} cells "
                    f"({share:.0%} > {frac:.0%})")
        if level == "ok":
            for name in ("cap", "rail"):
                share = self.flags.get(name, 0) / self.done
                if share > 0.75:
                    level = "warn"
                    reasons.append(
                        f"{name}: {self.flags[name]}/{self.done} cells "
                        f"({share:.0%}) -- shapes may be artefacts, see RESULTS.md")
        return level, reasons

    def eta_s(self) -> float | None:
        """Remaining time, estimated from RECENT cells, not the run average.

        A flat average is badly wrong for this grid: S0/S1 are instant and the
        high-rank S4 cells cost ~100x more, so early on a run-average ETA reads
        "12 seconds" for something that takes twenty minutes -- misleading in
        exactly the situation the monitor exists for. Using a trailing window
        tracks the cost regime the run is actually in. Still an estimate: it
        cannot see a cost jump that has not happened yet, so it is reported
        alongside seconds-per-cell rather than instead of it.
        """
        if not self.total or self.done == 0:
            return None
        recent = [c["seconds"] for c in self.recent
                  if isinstance(c.get("seconds"), (int, float))]
        per = (sum(recent) / len(recent)) if recent else (
            (time.time() - self.t0) / self.done)
        return per * (self.total - self.done)

    # -- output ------------------------------------------------------------

    def snapshot(self) -> dict:
        level, reasons = self.health()
        el = time.time() - self.t0
        return {
            "run": self.run_label, "stage": self.stage,
            "cells_done": self.done, "cells_total": self.total,
            "elapsed_s": round(el, 1), "elapsed": self._hms(el),
            "eta_s": round(self.eta_s(), 1) if self.eta_s() else None,
            "eta": self._hms(self.eta_s()) if self.eta_s() else "unknown",
            "seconds_per_cell": round(el / self.done, 1) if self.done else None,
            "health": level, "health_reasons": reasons,
            "flag_counts": dict(self.flags),
            "notes": self.notes[-20:],
            "recent_cells": self.recent,
            "all_cells": self.all_cells,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def write(self, force: bool = False) -> None:
        """Durable write. Throttled to once a second unless forced.

        flush + fsync because a Drive-backed FUSE mount can hold a buffered
        write indefinitely, and the whole point of this file is that it
        survives the process dying.
        """
        if not self.enabled:
            return
        now = time.time()
        if not force and now - self._last_write < 1.0:
            return
        self._last_write = now
        snap = self.snapshot()
        self._atomic(self.outdir / "progress.json", json.dumps(snap, indent=1,
                                                              default=str))
        self._atomic(self.outdir / "progress.txt", self.render(snap))

    @staticmethod
    def _atomic(path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @staticmethod
    def _hms(s) -> str:
        if s is None:
            return "unknown"
        s = int(s)
        return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"

    def render(self, snap: dict | None = None) -> str:
        s = snap or self.snapshot()
        icon = {"ok": "OK", "warn": "WARN", "stop": "STOP"}[s["health"]]
        pct = (f"{100 * s['cells_done'] / s['cells_total']:.0f}%"
               if s["cells_total"] else "?")
        lines = [
            f"Stage -1 progress -- {s['run']}",
            f"updated {s['updated_at']}",
            "",
            f"  stage        {s['stage']}",
            f"  cells        {s['cells_done']}/{s['cells_total'] or '?'}  ({pct})",
            f"  elapsed      {s['elapsed']}    eta {s['eta']}"
            f"    ({s['seconds_per_cell']}s/cell)",
            f"  health       {icon}",
        ]
        for r in s["health_reasons"]:
            lines.append(f"               - {r}")
        lines += ["", "  flags counted:"]
        for k, v in s["flag_counts"].items():
            share = f"{100 * v / s['cells_done']:.0f}%" if s["cells_done"] else "-"
            lines.append(f"    {k:<16s} {v:>4d}  ({share})")
        cells = s.get("all_cells") or s["recent_cells"]
        lines += ["", f"  all {len(cells)} completed cells:",
                  "    arm       teach rung C         VNME        R2   sweeps  flags"]
        for c in cells:
            v, r2 = c.get("vnme"), c.get("r2")
            fl = ",".join(c["flags"]) if c["flags"] else ""
            vs = f"{v:.4e}" if isinstance(v, float) else str(v)
            rs = f"{r2:8.5f}" if isinstance(r2, float) else "       -"
            lines.append(
                f"    {str(c.get('arm') or ''):9s} {str(c.get('teacher') or ''):5s} "
                f"{str(c.get('student') or ''):4s} {str(c.get('complexity')):<9s} "
                f"{vs:>11s} {rs} {str(c.get('sweeps')):>6s}  {fl}")
        if s["notes"]:
            lines += ["", "  notes:"] + [f"    {n}" for n in s["notes"]]
        lines += ["", "  This file is rewritten after every fit. Safe to read at",
                  "  any time; safe to lose -- checkpoint.jsonl is the resume state."]
        return "\n".join(lines) + "\n"
