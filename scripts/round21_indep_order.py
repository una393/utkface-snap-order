#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-specified independent replication of the ordering contrast (M1).

Design fixed before any seed-8..15 reading was inspected:
  training: relu_qat head, ema_before vs ema_after, interval N=20, split_seed 0,
            seeds 8..15 (eight fresh initializations), lr 1e-4, 20 epochs,
            batch 64, bf16, grad clip 1.0, EMA decay 0.99.
  primary:  8-bit deployment MAE on the held-out 1,556 images that took no part
            in epoch selection; contrast d = ema_before - ema_after, paired by seed.
  test:     paired t 95 % interval; TOST at margin 0.0016 (larger one-sided p);
            exact two-sided sign test. FP32 transfer and first400 are secondary.
  label:    independent replication, pre-specified by the authors, not externally
            registered; it cannot be called confirmatory.

Evaluation reuses round20_mechanism.eval_task (same forward / qdq chain), with a
calibration gate against quant_runs/heldout_eval_v3.csv on a published run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import deploy_table as dt                       # noqa: E402
import heldout_eval as he                       # noqa: E402
import round20_mechanism as mech                # noqa: E402

RAW = "data/utkface_raw224.npy"
DATA = "D:/data/utkface/UTKFace"
V3 = Path("quant_runs/heldout_eval_v3.csv")
OUT_JSON = Path("quant_runs/indep_order_stats.json")
OUT_MD = Path("quant_runs/indep_order_report.md")
CACHE = Path("quant_runs/mechanism_cache")
SUBSETS = ("heldout_1556", "first400")
CALIB = "utk-relu_qat-after_snap-s0-1793033217"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def entries():
    out = []
    for d in sorted(Path("results_indep_order").glob("utk-relu_qat-*")):
        rj = d / "result.json"
        if not rj.exists():
            raise SystemExit("%s: missing result.json" % d)
        res = jload(rj)
        a = res["args"]
        seed = int(a["seed"])
        sp = dt.split_seed_of(a, seed, d.name)
        ok = (a.get("head") == "relu_qat" and a.get("ema_mode") in ("before_snap", "after_snap")
              and abs(float(a.get("ema_decay", -1)) - 0.99) < 1e-12
              and int(a.get("epochs", -1)) == 20 and int(a.get("batch_size", -1)) == 64
              and abs(float(a.get("lr", -1)) - 1e-4) < 1e-12
              and int(a.get("snap_every", -1)) == 20 and sp == 0)
        if not ok:
            raise SystemExit("%s: metadata mismatch" % d)
        out.append({"run": d.name, "dir": d.as_posix(), "sp": sp, "seed": seed,
                    "ema_mode": a["ema_mode"]})
    modes = {}
    for e in out:
        modes.setdefault(e["ema_mode"], []).append(e["seed"])
    for k, v in modes.items():
        if sorted(v) != list(range(8, 16)):
            raise SystemExit("mode %s seeds %s" % (k, sorted(v)))
    if len(out) != 16:
        raise SystemExit("expected 16 runs, got %d" % len(out))
    return out


def tost(diffs, margin=0.0016):
    m = st.fmean(diffs)
    se = st.stdev(diffs) / math.sqrt(len(diffs))
    df = len(diffs) - 1
    return max(float(sps.t.sf(abs((m + margin) / se), df)),
               float(sps.t.sf(abs((m - margin) / se), df)))


def sign_p(diffs):
    k = sum(1 for x in diffs if x > 0)
    n = len(diffs)
    lo = min(k, n - k)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n)


def stats(diffs):
    m = st.fmean(diffs)
    sd = st.stdev(diffs)
    se = sd / math.sqrt(len(diffs))
    df = len(diffs) - 1
    t = sps.t.ppf(0.975, df)
    return {"mean": m, "sd": sd, "se": se, "df": df,
            "lo": m - t * se, "hi": m + t * se,
            "p": float(2 * sps.t.sf(abs(m / se), df)),
            "tost": tost(diffs), "sign_p": sign_p(diffs),
            "positive": sum(1 for x in diffs if x > 0), "n": len(diffs), "diffs": diffs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()

    assert (he.VAL_RATIO, he.N_FIRST, he.N_MON) == (0.15, 400, 2000)
    ents = entries()
    tasks = [{"run": e["run"], "dir": e["dir"], "sp": e["sp"], "ema_mode": e["ema_mode"]}
             for e in ents]
    tasks += [{"run": CALIB, "dir": "results/" + CALIB, "sp": 0, "ema_mode": "after_snap"}]
    tasks.sort(key=lambda t: t["dir"])
    CACHE.mkdir(parents=True, exist_ok=True)

    def cp(t):
        return CACHE / (t["dir"].replace("/", "_").replace(chr(92), "_") + ".json")

    R, pending = {}, []
    for t in tasks:
        c = cp(t)
        if c.exists():
            try:
                R[t["run"]] = json.loads(c.read_text(encoding="utf-8"))
                continue
            except Exception:
                pass
        pending.append(t)
    print("cached %d, pending %d" % (len(R), len(pending)), flush=True)
    if pending:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
                                 initializer=mech._init_worker,
                                 initargs=(a.raw, a.data, a.bs, a.threads)) as ex:
            for k, r in enumerate(ex.map(mech.eval_task, pending), 1):
                R[r["run"]] = r
                cp(pending[k - 1]).write_text(json.dumps(mech.jsafe(r), ensure_ascii=False),
                                              encoding="utf-8")
                print("  [%2d/%d] %-46s %5.1fs" % (k, len(pending), r["run"], r["seconds"]),
                      flush=True)
    if len(R) != len(tasks):
        raise SystemExit("missing evaluations")

    v3 = {}
    for r in csv.DictReader(open(V3, encoding="utf-8")):
        if r["subset"] == "heldout_1556":
            v3[r["run"]] = r
    dev = max(abs(R[CALIB]["mae"][tag]["heldout_1556"] - float(v3[CALIB][col]))
              for tag, col in (("fp32", "mae_fp32"), ("b8", "mae_8")))
    print("[gate] calibration run vs v3 max|d| %.3e" % dev, flush=True)
    if dev > 1e-4:
        raise SystemExit(2)

    before = {e["seed"]: e for e in ents if e["ema_mode"] == "before_snap"}
    after = {e["seed"]: e for e in ents if e["ema_mode"] == "after_snap"}
    out = {"meta": {"script": "scripts/round21_indep_order.py", "margin": 0.0016,
                    "seeds": list(range(8, 16)), "n": 8, "df": 7,
                    "primary": "8-bit deployment MAE, held-out 1,556",
                    "label": "independent, author pre-specified, not externally registered",
                    "calibration_max_dev": dev}}
    for subset in SUBSETS:
        for prec in ("b8", "fp32"):
            d = [R[before[s]["run"]]["mae"][prec][subset] - R[after[s]["run"]]["mae"][prec][subset]
                 for s in sorted(before)]
            out.setdefault(subset, {})[prec] = stats(d)
    OUT_JSON.write_text(json.dumps(mech.jsafe(out), ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# Independent ordering replication (seeds 8-15)", "",
             "Calibration gate vs heldout_eval_v3.csv: max|d| = %.3e" % dev, ""]
    for subset in SUBSETS:
        for prec, lab in (("b8", "8 bit (primary)"), ("fp32", "FP32 transfer")):
            s = out[subset][prec]
            lines.append("## %s - %s" % (subset, lab))
            lines.append("mean %+0.6f, 95 %% CI [%+0.6f, %+0.6f], %d/8 positive, "
                         "paired t p = %.2e, TOST p = %.2e, sign p = %.2e"
                         % (s["mean"], s["lo"], s["hi"], s["positive"], s["p"],
                            s["tost"], s["sign_p"]))
            lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
