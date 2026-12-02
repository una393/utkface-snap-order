#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R-01 补臂：随机舍入 x interval 20（8 seeds）对照 nearest@20 与 projection-off。

只 load best.pth 做前向，不训练。复用 round20_mechanism.py 的评测链路
（heldout_eval.build_views/gather/forward_all/mae + deploy_table.qdq_），
因此与 Table 3 的 a/b 及 SR@1 臂逐格同口径。

run 来源：
  results_sr20/  随机舍入，N=20，lr 1e-4，20 轮，split_seed 0，seeds 0..7（本脚本新评）
  results/       主序列 live@20（nearest）与 live@off，seeds 0..7（deploy_table_v4.csv）

口径：held-out 1556（主），first400（次）。8 bit = 仅权重 fake quant。
闸门：G0 全部返回；G1 SR 元数据；G2 参照 run 与 heldout_eval_v3.csv 逐格复现。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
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
OUT_JSON = Path("quant_runs/sr20_stats.json")
OUT_MD = Path("quant_runs/sr20_report.md")
CACHE = Path("quant_runs/mechanism_cache")
SUBSETS = ("heldout_1556", "first400")
PRECS = ("fp32", "b8")
LABEL = {"fp32": "FP32", "b8": "8 bit"}


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sr_entries():
    out = []
    for d in sorted(Path("results_sr20").glob("utk-relu_qat-*")):
        rj = d / "result.json"
        if not rj.exists():
            raise SystemExit("%s: 缺 result.json" % d)
        res = jload(rj)
        a = res["args"]
        seed = int(a["seed"])
        sp = dt.split_seed_of(a, seed, d.name)
        checks = {
            "head": a.get("head") == "relu_qat",
            "ema_mode": a.get("ema_mode") == "none",
            "lr": abs(float(a.get("lr", -1)) - 1e-4) < 1e-12,
            "epochs": int(a.get("epochs", -1)) == 20,
            "snap_every": int(a.get("snap_every", -1)) == 20,
            "batch": int(a.get("batch_size", -1)) == 64,
            "sp0": sp == 0,
        }
        if not all(checks.values()):
            raise SystemExit("%s: 元数据不符 %s" % (d, checks))
        out.append({"run": d.name, "dir": d.as_posix(), "sp": sp, "seed": seed,
                    "ema_mode": "none", "group": "sr20"})
    out.sort(key=lambda e: e["seed"])
    if [e["seed"] for e in out] != list(range(8)):
        raise SystemExit("results_sr20 的 seed 应为 0..7，实际 %s" % [e["seed"] for e in out])
    return out


def main_entries():
    # 用 deploy_table_v4.csv 取 run 清单（与机制脚本同一参照）
    v4 = list(csv.DictReader(open("quant_runs/deploy_table_v4.csv", encoding="utf-8")))
    out = []
    for r in v4:
        if r["mode"] != "none" or int(r["split_seed"]) != 0:
            continue
        if int(r["seed"]) not in range(8):
            continue
        if int(r["snap_every"]) not in (0, 20):
            continue
        d = Path("results") / r["run"]
        res = jload(d / "result.json")
        a = res["args"]
        seed = int(r["seed"])
        out.append({"run": r["run"], "dir": d.as_posix(), "sp": 0, "seed": seed,
                    "ema_mode": "none", "group": "live20" if int(r["snap_every"]) == 20 else "off"})
    for g in ("live20", "off"):
        n = len([e for e in out if e["group"] == g])
        if n != 8:
            raise SystemExit("%s 的参照 run 应为 8，实际 %d" % (g, n))
    return out


def tost(diffs, margin=0.0016):
    m = statistics.fmean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    df = len(diffs) - 1
    p_lo = float(sps.t.sf(abs((m + margin) / se), df))
    p_hi = float(sps.t.sf(abs((m - margin) / se), df))
    return max(p_lo, p_hi)


def contrast(a_ents, b_ents, R, subset, prec):
    am = {e["seed"]: e for e in a_ents}
    bm = {e["seed"]: e for e in b_ents}
    seeds = sorted(set(am) & set(bm))
    d = [R[am[s]["run"]]["mae"][prec][subset] - R[bm[s]["run"]]["mae"][prec][subset]
         for s in seeds]
    s = mech.st_summary(d)
    s.update(seeds=seeds, diffs=d, tost_p=tost(d))
    return s


def fmt(s, nd=6):
    return "%+.*f [%+.*f, %+.*f]" % (nd, s["mean"], nd, s["ci_lo"], nd, s["ci_hi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()

    assert (he.VAL_RATIO, he.N_FIRST, he.N_MON) == (0.15, 400, 2000), "heldout_eval 常量被改过"
    sr = sr_entries()
    ref = main_entries()
    tasks = [{"run": e["run"], "dir": e["dir"], "sp": e["sp"], "ema_mode": e["ema_mode"]}
             for e in sr + ref]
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
    print("缓存 %d，待算 %d（%d 进程 x %d 线程）" % (len(R), len(pending), a.workers, a.threads), flush=True)
    if pending:
        if a.workers <= 1:
            mech._init_worker(a.raw, a.data, a.bs, a.threads)
            for k, t in enumerate(pending, 1):
                r = mech.eval_task(t)
                R[r["run"]] = r
                cp(t).write_text(json.dumps(mech.jsafe(r), ensure_ascii=False), encoding="utf-8")
                print("  [%2d/%d] %-46s %5.1fs" % (k, len(pending), r["run"], r["seconds"]), flush=True)
        else:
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
        raise SystemExit("有 run 未返回：%d/%d" % (len(R), len(tasks)))

    # ---------- G2：参照 run 与 heldout_eval_v3.csv 逐格复现 ----------
    v3 = {}
    for r in csv.DictReader(open(V3, encoding="utf-8")):
        if r["subset"] == "heldout_1556":
            v3[r["run"]] = r
    dev = []
    for e in ref:
        r3 = v3.get(e["run"])
        if not r3:
            continue
        for tag, col in (("fp32", "mae_fp32"), ("b8", "mae_8")):
            dv = abs(R[e["run"]]["mae"][tag]["heldout_1556"] - float(r3[col]))
            dev.append(dv)
    mx = max(dev) if dev else float("nan")
    print("[gate G2] %s  参照 run vs heldout_eval_v3.csv max|d| = %.3e" %
          ("OK" if mx <= 1e-4 else "FAIL", mx), flush=True)
    if mx > 1e-4:
        raise SystemExit(2)

    g = {k: [e for e in sr + ref if e["group"] == k] for k in ("sr20", "live20", "off")}
    out = {"meta": {"script": "scripts/round20_sr20.py", "margin": 0.0016,
                    "subsets": SUBSETS, "gate_g2_max_dev": mx,
                    "n": 8, "df": 7}}
    for subset in SUBSETS:
        for prec in PRECS:
            cell = {}
            cell["sr_minus_off"] = contrast(g["sr20"], g["off"], R, subset, prec)
            cell["sr_minus_live20"] = contrast(g["sr20"], g["live20"], R, subset, prec)
            cell["live20_minus_off"] = contrast(g["live20"], g["off"], R, subset, prec)
            out.setdefault(subset, {})[prec] = cell
    out["sr_cells"] = {e["run"]: {"seed": e["seed"],
                                  "fp32": R[e["run"]]["mae"]["fp32"],
                                  "b8": R[e["run"]]["mae"]["b8"],
                                  "grid_rms": R[e["run"]]["grid_rms"],
                                  "on_grid": R[e["run"]]["on_grid"]} for e in g["sr20"]}

    OUT_JSON.write_text(json.dumps(mech.jsafe(out), ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# SR at interval 20 (R-01 arm)", "",
             "G2 gate: reference runs vs heldout_eval_v3.csv max|d| = %.3e" % mx, ""]
    for subset in SUBSETS:
        lines.append("## %s" % subset)
        for prec in PRECS:
            c = out[subset][prec]
            lines.append("### %s" % LABEL[prec])
            lines.append("| contrast | mean [95% CI] | +/n | p | TOST p (0.0016) |")
            lines.append("|---|---|---|---|---|")
            for key, lbl in (("sr_minus_off", "SR@20 - off"),
                             ("sr_minus_live20", "SR@20 - live@20"),
                             ("live20_minus_off", "live@20 - off")):
                s = c[key]
                pos = sum(1 for x in s["diffs"] if x > 0)
                lines.append("| %s | %s | %d/%d | %.2e | %.2e |" %
                             (lbl, fmt(s), pos, len(s["diffs"]), s["p"], s["tost_p"]))
            lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
