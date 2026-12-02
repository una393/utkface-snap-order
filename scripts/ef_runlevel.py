"""Run-level comparison of the four N = 1 arms: off, nearest, SR, EF.

EF is evaluated from its checkpoints on the same fixed-split held-out 1,556
images of split_seed 0. off and nearest are re-evaluated from their checkpoints
through the same harness. SR checkpoints were not saved by the original runs, so
its per-seed values are read from quant_runs/mechanism_stats.json (table3, the
artifact behind the paper's SR row), which used the same views and quantizer.

Writes quant_runs/ef_runlevel.csv (per seed) and quant_runs/ef_runlevel.json
(paired summaries, recovery shares, exact sign tests).
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data.utkface import scan                       # noqa: E402
from models.net import DrivingNet                   # noqa: E402
import deploy_table as dt                           # noqa: E402
import heldout_eval as he                           # noqa: E402

T975_7 = 2.3646
SEEDS = list(range(8))


def pick_run(root: Path, seed: int) -> Path:
    hits = [p for p in root.glob("utk-relu_qat-none-s%d-*" % seed) if (p / "best.pth").exists()]
    if len(hits) != 1:
        raise SystemExit("%s seed %d: %d runs" % (root, seed, len(hits)))
    return hits[0]


def sources() -> dict[str, dict[int, Path]]:
    rows = list(csv.DictReader(open(ROOT / "quant_runs" / "heldout_eval_v3.csv", encoding="utf-8")))
    idx = {}
    for r in rows:
        if r["subset"] == "heldout_1556" and r["mode"] == "none" and r["split_seed"] == "0":
            idx[(r["N"], int(r["seed"]))] = ROOT / "results" / r["run"]
    return {
        "off": {s: idx[("0", s)] for s in SEEDS},
        "nearest": {s: idx[("1", s)] for s in SEEDS},
        "ef": {s: pick_run(ROOT / "results_pilot_ef", s) for s in SEEDS},
    }


def load_sr() -> dict:
    d = json.load(open(ROOT / "quant_runs" / "mechanism_stats.json", encoding="utf-8"))
    cell = d["table3"]["cells"]["SR@1"]
    return {"fp32_1556": cell["fp32"]["vals"], "mae8_1556": cell["b8"]["vals"],
            "fp32_1556_mean": cell["fp32"]["mean"]}


def eval_arms() -> list[dict]:
    recs = scan("D:/data/utkface/UTKFace")
    first, mon, held, val, mon_names, inter = he.build_views(recs, 0)
    assert len(held) == 1556, len(held)
    arr = np.load(ROOT / "data/utkface_raw224.npy", mmap_mode="r")
    u8 = he.gather(arr, first + held)
    yt = np.array([float(r["target"]) for r in first + held])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_t = torch.tensor(dt.MEAN, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    std_t = torch.tensor(dt.STD, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    src = sources()
    rows = []
    for arm in ("off", "nearest", "ef"):
        for s in SEEDS:
            run = src[arm][s]
            net = DrivingNet(head="relu_qat", grid=(14, 14), seq=1).to(dev)
            ck = torch.load(run / "best.pth", map_location="cpu")
            net.load_state_dict(ck["model_state_dict"], strict=False)
            net.eval()
            base = {k: v.detach().clone() for k, v in net.state_dict().items()}
            p32 = he.forward_all(net, u8, mean_t, std_t, dev)
            net.load_state_dict(base, strict=False)
            dt.qdq_(net, 8)
            p8 = he.forward_all(net, u8, mean_t, std_t, dev)
            rows.append(dict(arm=arm, seed=s, run=run.name, source="checkpoint",
                             fp32_1556=he.mae(p32[400:], yt[400:]),
                             mae8_1556=he.mae(p8[400:], yt[400:])))
            print("%-8s s%d  fp32 %.6f  8bit %.6f"
                  % (arm, s, rows[-1]["fp32_1556"], rows[-1]["mae8_1556"]), flush=True)
    sr = load_sr()
    for s in SEEDS:
        rows.append(dict(arm="sr", seed=s, run="results_sr/utk-relu_qat-none-s%d-*" % s,
                         source="mechanism_stats.json",
                         fp32_1556=sr["fp32_1556"][s], mae8_1556=sr["mae8_1556"][s]))
    return rows


def sign_p(k: int, n: int = 8) -> float:
    c = math.comb
    if k > n - k:
        k = n - k
    return min(1.0, 2 * sum(c(n, i) for i in range(k + 1)) / 2 ** n)


def summarize(rows: list[dict]) -> dict:
    by = {(r["arm"], r["seed"]): r for r in rows}
    res = {}
    for col in ("fp32_1556", "mae8_1556"):
        for a in ("off", "nearest", "sr", "ef"):
            vals = [by[(a, s)][col] for s in SEEDS]
            res.setdefault(col, {})[a] = {"mean": st.mean(vals), "sd": st.stdev(vals)}
        for name, x, y in (("ef_minus_off", "ef", "off"),
                           ("ef_minus_sr", "ef", "sr"),
                           ("ef_minus_nearest", "ef", "nearest"),
                           ("sr_minus_off", "sr", "off"),
                           ("nearest_minus_off", "nearest", "off")):
            d = [by[(x, s)][col] - by[(y, s)][col] for s in SEEDS]
            m, sd = st.mean(d), st.stdev(d)
            se = sd / math.sqrt(len(d))
            res.setdefault(col + "_paired", {})[name] = {
                "mean": m, "sd": sd, "se": se,
                "ci": [m - T975_7 * se, m + T975_7 * se],
                "positive": sum(1 for v in d if v > 0),
                "sign_p": sign_p(sum(1 for v in d if v > 0)),
                "per_seed": d,
            }
        rec = [1 - (by[("ef", s)][col] - by[("off", s)][col]) /
               (by[("nearest", s)][col] - by[("off", s)][col]) for s in SEEDS]
        res[col + "_recovery"] = {"per_seed": rec, "mean": st.mean(rec), "sd": st.stdev(rec)}
    return res


def main() -> None:
    rows = eval_arms()
    out_csv = ROOT / "quant_runs" / "ef_runlevel.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6f" % v if isinstance(v, float) else v) for k, v in r.items()})
    summary = summarize(rows)
    (ROOT / "quant_runs" / "ef_runlevel.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for col in ("fp32_1556", "mae8_1556"):
        print("\n== %s ==" % col)
        for a in ("off", "nearest", "sr", "ef"):
            v = summary[col][a]
            print("%-8s mean %.6f  sd %.6f" % (a, v["mean"], v["sd"]))
        for k, v in summary[col + "_paired"].items():
            print("%-18s %+0.6f [%+0.6f, %+0.6f]  %d/8  p=%.4f"
                  % (k, v["mean"], v["ci"][0], v["ci"][1], v["positive"], v["sign_p"]))
        rec = summary[col + "_recovery"]
        print("EF recovery      mean %.1f %%  sd %.1f %%" % (100 * rec["mean"], 100 * rec["sd"]))
    print("\nwrote", out_csv)


if __name__ == "__main__":
    main()
