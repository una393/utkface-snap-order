"""Adjudicate the five deployment-fidelity rules from one report bundle.

    python scripts/protocol_check.py --report quant_runs/protocol_demo.json \
        --out quant_runs/protocol_verdict.json
    python scripts/protocol_check.py --self-test

The checker does not train and does not re-quantize a checkpoint by itself.  It
consumes a `deployment-fidelity-report/1.0` JSON bundle -- the checkpoint's
residuals, per-node cosines with task MAE, paired runs, the ordering contrast and
the per-seed bit-width readings -- and returns one verdict per rule.  A rule with
missing inputs returns `insufficient-inputs`; it never guesses.  Rule 1 can also
be run from a checkpoint with `fidelity_check.py`; this script's rule 3 adjudicates
the evidence of a projection intervention whose training loop stays external.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

SCHEMA_REPORT = "deployment-fidelity-report/1.0"
SCHEMA_VERDICT = "deployment-fidelity-verdict/1.0"


# ----------------------------------------------------------------- statistics

def _betacf(a, b, x) -> float:
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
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


def t_sf(t: float, df: int) -> float:
    """Two-sided tail probability of Student's t."""
    if t <= 0:
        return 1.0
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) / a
        return front * _betacf(a, b, x)
    front = math.exp(math.log(1.0 - x) * b + math.log(x) * a - lbeta) / b
    return 1.0 - front * _betacf(b, a, 1.0 - x)


def t_crit(p_two: float, df: int) -> float:
    """Positive t with a two-sided tail probability p_two (bisection)."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_sf(mid, df) > p_two:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def paired(diffs: list[float], margin: float | None = None) -> dict:
    n = len(diffs)
    m = st.mean(diffs)
    sd = st.stdev(diffs) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    df = n - 1
    tc = t_crit(0.05, df) if df > 0 else float("nan")
    out = {"n": n, "df": df, "mean": m, "sd": sd, "se": se,
           "lo": m - tc * se, "hi": m + tc * se,
           "positive": sum(1 for x in diffs if x > 0),
           "p_t": t_sf(abs(m / se), df) if se and se > 0 else float("nan")}
    if margin is not None and se and se > 0:
        p_lo = 0.5 * t_sf(abs((m + margin) / se), df)
        p_hi = 0.5 * t_sf(abs((m - margin) / se), df)
        out["p_tost"] = max(p_lo, p_hi)
        out["mde80"] = (tc + t_crit(0.40, df)) * se
    return out


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = _rank(xs), _rank(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def bootstrap_spearman(xs: list[float], ys: list[float], draws: int = 5000) -> list[float]:
    rng = random.Random(0)
    n = len(xs)
    vals = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(spearman([xs[i] for i in idx], [ys[i] for i in idx]))
    vals.sort()
    return [vals[int(0.025 * draws)], vals[int(0.975 * draws) - 1]]


# -------------------------------------------------------------------- rules

def rule1_fidelity(r: dict) -> dict:
    fid, q = r.get("fidelity") or {}, r.get("quantizers") or {}
    need = [k for k in ("rho", "rho_centered", "kappa", "decimals") if k not in fid]
    if need:
        return {"rule": 1, "name": "fidelity-admission", "status": "insufficient-inputs",
                "inputs_missing": need, "details": {}}
    rho, rc, kappa = float(fid["rho"]), float(fid["rho_centered"]), float(fid["kappa"])
    d = int(fid["decimals"])
    h = 10.0 ** (-d)
    tau = kappa * math.sqrt(h - h * h / 4.0)
    tr, dp = q.get("training") or {}, q.get("deployment") or {}
    mismatch = (tr.get("bits") != dp.get("bits")
                or tr.get("rounding") != dp.get("rounding")
                or tr.get("operator") != dp.get("operator"))
    missing_floor = [k for k in ("n", "noise_floor") if k not in fid]
    if mismatch:
        status = "report-rho-only"
    elif kappa < 1e-3:
        status = "centered-cosine-undefined"
    elif kappa <= rc:
        status = "no-resolution-guarantee"
    elif rc <= tau:
        status = "drop-metric"
    else:
        status = "quote-with-provenance"
    if missing_floor and status in ("drop-metric", "quote-with-provenance"):
        status = "insufficient-inputs"
    return {"rule": 1, "name": "fidelity-admission", "status": status,
            "inputs_missing": missing_floor if status == "insufficient-inputs" else [],
            "details": {"rho": rho, "rho_centered": rc, "kappa": kappa,
                        "decimals": d, "sharp_tau": tau, "quantizer_mismatch": mismatch}}


def rule2_rank(r: dict) -> dict:
    rows = [x for x in (r.get("per_node") or [])
            if "cosine" in x and "task_mae" in x]
    if len(rows) < 3:
        return {"rule": 2, "name": "cosine-ranking", "status": "insufficient-inputs",
                "inputs_missing": ["per_node (>=3 rows with cosine and task_mae)"], "details": {}}
    xs = [float(x["cosine"]) for x in rows]
    ys = [float(x["task_mae"]) for x in rows]
    rho = spearman(xs, ys)
    lo, hi = bootstrap_spearman(xs, ys)
    if hi < 0:
        status = "cosine-order-matches-cost"
    elif lo > 0:
        status = "cosine-order-inverted"
    else:
        status = "do-not-rank"
    return {"rule": 2, "name": "cosine-ranking", "status": status, "inputs_missing": [],
            "details": {"n": len(rows), "spearman": rho, "bootstrap_ci": [lo, hi],
                        "note": "cosine higher should pair with task MAE lower"}}


def _arm_diffs(runs: list[dict], ref: str, arm: str) -> list[float] | None:
    by_arm: dict[str, dict[int, float]] = {}
    for x in runs:
        if "seed" in x and "arm" in x and "mae" in x:
            by_arm.setdefault(str(x["arm"]), {})[int(x["seed"])] = float(x["mae"])
    if ref not in by_arm or arm not in by_arm:
        return None
    seeds = sorted(set(by_arm[ref]) & set(by_arm[arm]))
    return [by_arm[arm][s] - by_arm[ref][s] for s in seeds]


def rule3_projection(r: dict) -> dict:
    runs = r.get("paired_runs") or []
    arms_cfg = r.get("arms") or {}
    master_free = bool(arms_cfg.get("master_free_required", False))
    margin = float(arms_cfg.get("equivalence_margin", 0.0016))
    contrasts = {}
    status = "not-resolved"
    if master_free:
        tests = ["stochastic", "error_feedback"]
        for arm in tests:
            diffs = _arm_diffs(runs, "nearest", arm)
            if diffs and len(diffs) >= 2:
                s = paired(diffs, margin)
                contrasts[arm + "-minus-nearest"] = s
                if s["hi"] < 0:
                    status = "use-" + arm
                    break
    else:
        for arm in ["N1", "N20"]:
            diffs = _arm_diffs(runs, "off", arm)
            if diffs and len(diffs) >= 2:
                s = paired(diffs, margin)
                contrasts[arm + "-minus-off"] = s
                if s["lo"] > 0:
                    status = "switch-projection-off"
    if not contrasts:
        return {"rule": 3, "name": "projection-decision", "status": "insufficient-inputs",
                "inputs_missing": ["paired_runs (>=2 paired seeds for the reference and one test arm)"],
                "details": {}}
    return {"rule": 3, "name": "projection-decision", "status": status,
            "inputs_missing": [], "details": {"master_free_required": master_free,
                                              "contrasts": contrasts}}


def rule4_ordering(r: dict) -> dict:
    o = r.get("ordering") or {}
    diffs = [float(x) for x in (o.get("diffs") or [])]
    if len(diffs) < 2 or "margin" not in o:
        return {"rule": 4, "name": "ordering-claim", "status": "insufficient-inputs",
                "inputs_missing": ["ordering.diffs (>=2) and ordering.margin"], "details": {}}
    margin = float(o["margin"])
    s = paired(diffs, margin)
    if not o.get("margin_prespecified", False):
        status = "exploratory"
    elif abs(s["mean"]) >= margin:
        status = "effect-exceeds-margin"
    elif s["p_tost"] < 0.05:
        status = "no-effect-at-margin-detected"
    else:
        status = "not-resolved"
    return {"rule": 4, "name": "ordering-claim", "status": status, "inputs_missing": [],
            "details": {"margin": margin, "prespecified": bool(o.get("margin_prespecified")),
                        "provenance": o.get("provenance", ""), "paired": s}}


def rule5_bitwidth(r: dict) -> dict:
    b = r.get("bitwidth") or {}
    rows = [x for x in (b.get("per_seed") or []) if "mae_low" in x and "mae_high" in x]
    if len(rows) < 2:
        return {"rule": 5, "name": "bitwidth-ranking", "status": "insufficient-inputs",
                "inputs_missing": ["bitwidth.per_seed (>=2 rows with mae_low and mae_high)"],
                "details": {}}
    diffs = [float(x["mae_low"]) - float(x["mae_high"]) for x in rows]
    s = paired(diffs, float(b.get("margin", 0.0)) or None)
    med = st.median(diffs)
    rng = random.Random(0)
    boots = []
    for _ in range(2000):
        idx = [rng.randrange(len(diffs)) for _ in diffs]
        boots.append(st.median([diffs[i] for i in idx]))
    boots.sort()
    cilo, cihi = boots[49], boots[1949]
    if s["lo"] > 0 or s["hi"] < 0:
        status = "rankable"
    else:
        status = "not-resolvable"
    return {"rule": 5, "name": "bitwidth-ranking", "status": status, "inputs_missing": [],
            "details": {"low": b.get("low"), "high": b.get("high"), "paired": s,
                        "median_diff": med, "median_bootstrap_ci": [cilo, cihi],
                        "note": "diff = mae_low - mae_high; positive means low bit worse", "axis": "bit-width; not the 4-bit ordering axis"}}


RULES = [rule1_fidelity, rule2_rank, rule3_projection, rule4_ordering, rule5_bitwidth]


# ----------------------------------------------------------------- self-test

def _report(**kw) -> dict:
    base = {"schema": SCHEMA_REPORT}
    base.update(kw)
    return base


def self_test() -> int:
    cases = []
    # rule 1
    q = {"training": {"operator": "poc", "bits": 8, "rounding": "rtn"},
         "deployment": {"operator": "poc", "bits": 8, "rounding": "rtn"}}
    fid = {"rho": 0.0035, "rho_centered": 0.0035, "kappa": 0.9999, "decimals": 4,
           "n": 200, "noise_floor": 1e-4}
    cases.append(("rule1-drop", rule1_fidelity(_report(fidelity=fid, quantizers=q))["status"], "drop-metric"))
    cases.append(("rule1-quote", rule1_fidelity(_report(fidelity={**fid, "rho_centered": 2e-2}, quantizers=q))["status"], "quote-with-provenance"))
    cases.append(("rule1-mismatch", rule1_fidelity(_report(fidelity=fid, quantizers={"training": q["training"], "deployment": {**q["deployment"], "bits": 4}}))["status"], "report-rho-only"))
    cases.append(("rule1-undefined", rule1_fidelity(_report(fidelity={**fid, "kappa": 5e-4}, quantizers=q))["status"], "centered-cosine-undefined"))
    cases.append(("rule1-nofloor", rule1_fidelity(_report(fidelity={k: v for k, v in fid.items() if k not in ("n", "noise_floor")}, quantizers=q))["status"], "insufficient-inputs"))
    # rule 2
    cos_up = [0.990, 0.985, 0.980, 0.975, 0.970, 0.965, 0.960, 0.955]
    mae_up = [0.050, 0.055, 0.060, 0.065, 0.070, 0.075, 0.080, 0.085]
    cases.append(("rule2-match", rule2_rank(_report(per_node=[
        {"cosine": c, "task_mae": m} for c, m in zip(cos_up, mae_up)]))["status"],
        "cosine-order-matches-cost"))
    cases.append(("rule2-inverted", rule2_rank(_report(per_node=[
        {"cosine": c, "task_mae": m} for c, m in zip(cos_up, mae_up[::-1])]))["status"],
        "cosine-order-inverted"))
    # rule 3
    runs = [{"seed": s, "arm": "off", "mae": 0.05} for s in range(8)]
    runs += [{"seed": s, "arm": "N1", "mae": 0.07} for s in range(8)]
    cases.append(("rule3-off", rule3_projection(_report(paired_runs=runs, arms={}))["status"], "switch-projection-off"))
    mf = runs + [{"seed": s, "arm": "nearest", "mae": 0.07} for s in range(8)]
    mf += [{"seed": s, "arm": "stochastic", "mae": 0.05} for s in range(8)]
    cases.append(("rule3-mf", rule3_projection(_report(paired_runs=mf, arms={"master_free_required": True}))["status"], "use-stochastic"))
    # rule 4
    cases.append(("rule4-pass", rule4_ordering(_report(ordering={
        "diffs": [0.0001, -0.0001, 0.0, 0.0002, -0.0002, 0.0001, -0.0001, 0.0],
        "margin": 0.0016, "margin_prespecified": True, "provenance": "freeze"}))["status"], "no-effect-at-margin-detected"))
    cases.append(("rule4-exploratory", rule4_ordering(_report(ordering={
        "diffs": [0.0001, -0.0001], "margin": 0.0016, "margin_prespecified": False}))["status"], "exploratory"))
    # rule 5
    cases.append(("rule5-rank", rule5_bitwidth(_report(bitwidth={"low": 4, "high": 8, "per_seed": [
        {"mae_low": 0.09, "mae_high": 0.06}, {"mae_low": 0.10, "mae_high": 0.06},
        {"mae_low": 0.11, "mae_high": 0.06}, {"mae_low": 0.09, "mae_high": 0.06}]}))["status"], "rankable"))
    ok = True
    for name, got, want in cases:
        good = got == want
        ok &= good
        print("%-24s %-34s %s" % (name, got, "ok" if good else "MISMATCH want " + want))
    return 0 if ok else 1


# ---------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", help="deployment-fidelity-report/1.0 JSON bundle")
    ap.add_argument("--out", default="quant_runs/protocol_verdict.json")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any rule has missing inputs")
    ap.add_argument("--json", action="store_true", help="print only the verdict JSON")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.report:
        ap.error("--report is required unless --self-test is used")
    report = json.loads(Path(a.report).read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA_REPORT:
        print("warning: report schema is %r, expected %r" % (report.get("schema"), SCHEMA_REPORT))
    verdicts = [fn(report) for fn in RULES]
    out = {"schema": SCHEMA_VERDICT, "report": str(a.report), "rules": verdicts}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if not a.json:
        print("%-3s %-24s %-34s %s" % ("", "rule", "status", "missing"))
        for v in verdicts:
            print("%-3d %-24s %-34s %s" % (v["rule"], v["name"], v["status"],
                                           ", ".join(v.get("inputs_missing") or [])))
        print("wrote", a.out)
    else:
        print(json.dumps(out, indent=2))
    if a.strict and any(v["status"] == "insufficient-inputs" for v in verdicts):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
