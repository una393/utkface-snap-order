"""All six CIFAR arms on the clean 5,000-image split.

Reads logs/cifar_clean_runs.jsonl (endpoints) and logs/cifar_clean_runs_rest.jsonl
(the other four arms), takes test_err_live from each result.json, and reports the
per-arm mean accuracy and the five paired contrasts against projection off
(live@inf), with 95 % t intervals (df = 7) and exact sign tests.

    python scripts/cifar_clean_full.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T975 = 2.3646
ARMS = ["live@inf", "live@20", "live@5", "live@1", "ema_after@20", "ste@1"]


def sign_p(k: int, n: int = 8) -> float:
    if k > n - k:
        k = n - k
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load() -> dict[tuple[str, int], dict]:
    rec = {}
    for name in ("cifar_clean_runs.jsonl", "cifar_clean_runs_rest.jsonl"):
        p = ROOT / "logs" / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            j = json.loads((ROOT / r["dir"] / "result.json").read_text(encoding="utf-8"))
            rec[(r["arm"], int(r["seed"]))] = j
    return rec


def main() -> None:
    rec = load()
    missing = [(a, s) for a in ARMS for s in range(8) if (a, s) not in rec]
    if missing:
        raise SystemExit("missing runs: %s" % missing[:8])
    err = {a: [rec[(a, s)]["test_err_live"] for s in range(8)] for a in ARMS}
    off = err["live@inf"]
    rows = []
    for a in ARMS:
        rows.append(dict(arm=a, acc=1 - st.mean(err[a]), err=st.mean(err[a]),
                         sd=st.stdev(err[a])))
    out = ROOT / "quant_runs" / "cifar_clean_full.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "seed", "test_err", "test_acc"])
        w.writeheader()
        for a in ARMS:
            for s in range(8):
                w.writerow(dict(arm=a, seed=s, test_err="%.6f" % err[a][s],
                                test_acc="%.6f" % (1 - err[a][s])))
    print("%-14s %8s %8s" % ("arm", "acc %", "err %"))
    for r in rows:
        print("%-14s %8.2f %8.2f" % (r["arm"], 100 * r["acc"], 100 * r["err"]))
    print("\npaired contrasts against projection off (positive = worse):")
    for a in ARMS[1:]:
        d = [err[a][s] - off[s] for s in range(8)]
        m, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(8)
        p = sign_p(sum(1 for x in d if x > 0))
        print("%-14s %+0.4f pp  [%+0.4f, %+0.4f]  sd %.4f  %d/8 +  sign p %.4f"
              % (a, 100 * m, 100 * (m - T975 * se), 100 * (m + T975 * se), 100 * sd,
                 sum(1 for x in d if x > 0), p))
    d = [err["ste@1"][s] - err["live@1"][s] for s in range(8)]
    print("%-14s %+0.4f pp  %d/8 +" % ("ste - live@1", 100 * st.mean(d),
                                       sum(1 for x in d if x > 0)))
    print("wrote", out)


if __name__ == "__main__":
    main()
