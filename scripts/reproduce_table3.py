"""Recompute Table 3 from the released artifacts and fail on any mismatch.

Reads quant_runs/heldout_eval_v3.csv (main sequences, split_seed 0, held-out
1,556) and quant_runs/ste_v3.csv (straight-through arm), recomputes the six
pre-specified contrasts with paired t intervals, p values and Holm adjustment,
plus the pre-specified 8-bit order test, and compares them with the values
printed in Table 3 of the manuscript. Exits 1 on a mismatch beyond 2e-6 in any
mean or interval bound, or beyond 5 % in a p value or Holm-adjusted value.

    python scripts/reproduce_table3.py
"""
from __future__ import annotations

import csv
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T975_7 = 2.3646
TOL = 2e-6


def t_sf(t: float, df: int) -> float:
    """Two-sided upper tail of Student's t via the regularised incomplete beta."""
    x = df / (df + t * t)

    def betacf(a, b, x):
        MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            de = d * c
            h *= de
            if abs(de - 1.0) < EPS:
                break
        return h

    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) / a
        ib = front * betacf(a, b, x)
    else:
        front = math.exp(math.log(1.0 - x) * b + math.log(x) * a - lbeta) / b
        ib = 1.0 - front * betacf(b, a, 1.0 - x)
    return ib


def load() -> dict:
    rows = list(csv.DictReader(open(ROOT / "quant_runs" / "heldout_eval_v3.csv", encoding="utf-8")))
    d = {}
    for r in rows:
        if r["subset"] == "heldout_1556" and r["split_seed"] == "0":
            d[(r["mode"], r["N"], int(r["seed"]))] = r
    out = {"a": [], "b": [], "c": [], "d": [], "d8": [], "e": [], "f": []}
    for s in range(8):
        live1 = float(d[("none", "1", s)]["mae_fp32"])
        live20 = float(d[("none", "20", s)]["mae_fp32"])
        off = float(d[("none", "0", s)]["mae_fp32"])
        out["a"].append(live1 - off)
        out["b"].append(live20 - off)
        out["c"].append(float(d[("after_snap", "20", s)]["mae_fp32"]) - live20)
        out["d"].append(float(d[("before_snap", "20", s)]["mae_fp32"])
                        - float(d[("after_snap", "20", s)]["mae_fp32"]))
        out["d8"].append(float(d[("before_snap", "20", s)]["mae_8"])
                         - float(d[("after_snap", "20", s)]["mae_8"]))
    ste = list(csv.DictReader(open(ROOT / "quant_runs" / "ste_v3.csv", encoding="utf-8")))
    st8 = {(r["arm"], int(r["seed"])): r for r in ste if r["subset"] == "heldout_1556"}
    for s in range(8):
        e = float(st8[("ste", s)]["mae_8"])
        out["e"].append(e - float(d[("none", "1", s)]["mae_8"]))
        out["f"].append(e - float(d[("none", "0", s)]["mae_8"]))
    return out


def stats(x: list[float]) -> dict:
    m = st.mean(x)
    sd = st.stdev(x)
    se = sd / math.sqrt(len(x))
    t = abs(m) / se
    return dict(mean=m, se=se, lo=m - T975_7 * se, hi=m + T975_7 * se, p=t_sf(t, len(x) - 1))


def tost(x: list[float], margin: float = 0.0016) -> float:
    """Two one-sided tests at the pre-specified margin; the larger one-sided p."""
    m = st.mean(x)
    se = st.stdev(x) / math.sqrt(len(x))
    df = len(x) - 1
    p_lo = 0.5 * t_sf(abs((m + margin) / se), df)
    p_hi = 0.5 * t_sf(abs((m - margin) / se), df)
    return max(p_lo, p_hi)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


EXPECT = {
    "a": (+0.018457, +0.017498, +0.019415, 6.4e-10, 3.9e-9),
    "b": (+0.004723, +0.004028, +0.005417, 8.8e-7, 3.5e-6),
    "c": (-0.001377, -0.001798, -0.000957, 1.1e-4, 2.2e-4),
    "d": (+0.000029, -0.000249, +0.000307, 1.5e-6, 4.6e-6),
    "e": (-0.018441, -0.019571, -0.017310, 2.1e-9, 1.0e-8),
    "f": (-0.000097, -0.000817, +0.000623, 0.76, 0.76),
}
# The pre-specified 8-bit order test (Table 3, row d on the 8-bit basis); not in the Holm family.
EXPECT_D8 = (+0.000038, -0.000383, +0.000459, 2.5e-5)


def main() -> int:
    data = load()
    keys = ["a", "b", "c", "d", "e", "f"]
    got = {k: stats(v) for k, v in data.items()}
    got["d"]["p"] = tost(data["d"])
    adj = holm([got[k]["p"] for k in keys])
    for k, a in zip(keys, adj):
        got[k]["holm"] = a
    bad = 0
    print("%-3s %10s %10s %10s %10s %10s %10s %s"
          % ("", "mean", "lo", "hi", "p", "holm", "dmean", ""))
    for k in keys:
        s, e = got[k], EXPECT[k]
        dm = abs(s["mean"] - e[0])
        ok = dm <= TOL
        ok &= abs(s["lo"] - e[1]) <= TOL and abs(s["hi"] - e[2]) <= TOL
        ok &= abs(s["p"] - e[3]) <= max(5e-2 * e[3], 1e-12)
        ok &= abs(s["holm"] - e[4]) <= max(5e-2 * e[4], 1e-12)
        print("%-3s %+0.6f %+0.6f %+0.6f %9.2e %9.2e %9.2e %s"
              % (k, s["mean"], s["lo"], s["hi"], s["p"], s["holm"], dm,
                 "ok" if ok else "MISMATCH"))
        bad += 0 if ok else 1
    s8 = stats(data["d8"])
    s8["p"] = tost(data["d8"])
    e8 = EXPECT_D8
    dm8 = abs(s8["mean"] - e8[0])
    ok8 = (dm8 <= TOL and abs(s8["lo"] - e8[1]) <= TOL and abs(s8["hi"] - e8[2]) <= TOL
           and abs(s8["p"] - e8[3]) <= max(5e-2 * e8[3], 1e-12))
    print("%-3s %+0.6f %+0.6f %+0.6f %9.2e %9s %9.2e %s"
          % ("d8", s8["mean"], s8["lo"], s8["hi"], s8["p"], "-", dm8,
             "ok" if ok8 else "MISMATCH"))
    bad += 0 if ok8 else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
