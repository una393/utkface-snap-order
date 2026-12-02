"""Share of sub-half-grid updates at a projection event, from the mechanism logs.

Reads results_mech3/ (three seeds at intervals 1, 5 and 20, --log-mech) and
reports, per interval, the numel-weighted share of weight entries whose drift
since the previous projection is smaller than half a grid step ("below_half"),
together with the mean u/delta, the erased fraction 1 - s/u and the projection
coefficient. Writes quant_runs/mech_below_half.csv.

    python scripts/mech_below_half.py
"""
from __future__ import annotations

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    runs = []
    for d in sorted(Path("results_mech3").glob("utk-*")):
        f = d / "mech.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        if not rows or "below_half" not in rows[0]:
            continue
        n = int(json.load(open(d / "result.json", encoding="utf-8"))["args"]["snap_every"])
        seed = int(json.load(open(d / "result.json", encoding="utf-8"))["args"]["seed"])
        bh = st.mean(r["below_half"] for r in rows)
        ud = st.mean(r["u_over_delta"]["mean"] for r in rows)
        eg = st.mean(r["eaten_global"] for r in rows)
        pg = st.mean(r["proj_global"] for r in rows)
        runs.append(dict(run=d.name, seed=seed, N=n, events=len(rows),
                         below_half=bh, u_over_delta=ud, eaten_global=eg, proj_global=pg))
    if not runs:
        raise SystemExit("no runs with below_half in results_mech3/")
    out = ROOT / "quant_runs" / "mech_below_half.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(runs[0]))
        w.writeheader()
        for r in runs:
            w.writerow({k: ("%.6f" % v if isinstance(v, float) else v) for k, v in r.items()})
    print("%-4s %5s %8s %10s %12s %12s %12s" %
          ("N", "n", "events", "below_half", "u/delta", "eaten", "proj"))
    for N in sorted({r["N"] for r in runs}):
        g = [r for r in runs if r["N"] == N]
        print("%-4d %5d %8d %10.4f %12.4f %12.4f %12.4f"
              % (N, len(g), st.mean(r["events"] for r in g),
                 st.mean(r["below_half"] for r in g),
                 st.mean(r["u_over_delta"] for r in g),
                 st.mean(r["eaten_global"] for r in g),
                 st.mean(r["proj_global"] for r in g)))
    print("wrote", out)


if __name__ == "__main__":
    main()
