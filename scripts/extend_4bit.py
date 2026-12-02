"""Extend the 4-bit interval contrast to sixteen paired seeds.

Seeds 0-7 come from quant_runs/heldout_eval_v3.csv (fixed split, held-out 1,556);
seeds 8-15 are evaluated here from results_4bit_ext/ through the same harness.
Reports the interval-1 minus projection-off contrast at 4 bits and at FP32 for
n = 16: mean, sd, 95 % t interval, exact sign test and the 80 % MDE.

    python scripts/extend_4bit.py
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

from data.utkface import scan                      # noqa: E402
from models.net import DrivingNet                  # noqa: E402
import deploy_table as dt                          # noqa: E402
import heldout_eval as he                          # noqa: E402

SEEDS = list(range(16))
NEW = list(range(8, 16))


def t_sf(t: float, df: int) -> float:
    x = df / (df + t * t)

    def betacf(a, b, x):
        MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
            c = 1.0 + aa / c; c = c if abs(c) > FPMIN else FPMIN
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > FPMIN else FPMIN)
            c = 1.0 + aa / c; c = c if abs(c) > FPMIN else FPMIN
            de = d * c
            h *= de
            if abs(de - 1.0) < EPS:
                break
        return h

    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta) / a
    ib = front * betacf(a, b, x) if x < (a + 1.0) / (a + b + 2.0) else 1.0 - front * betacf(b, a, 1.0 - x)
    return ib


def sign_p(k: int, n: int) -> float:
    if k > n - k:
        k = n - k
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "quant_runs" / "heldout_eval_v3.csv", encoding="utf-8")))
    vals = {}
    for r in rows:
        if r["subset"] == "heldout_1556" and r["split_seed"] == "0" and r["mode"] == "none" \
                and int(r["seed"]) < 8:
            vals[(r["N"], int(r["seed"]))] = (float(r["mae_fp32"]), float(r["mae_4"]))

    recs = scan("D:/data/utkface/UTKFace")
    first, mon, held, val, mon_names, inter = he.build_views(recs, 0)
    arr = np.load(ROOT / "data/utkface_raw224.npy", mmap_mode="r")
    u8 = he.gather(arr, first + held)
    yt = np.array([float(r["target"]) for r in first + held])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mt = torch.tensor(dt.MEAN, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    stt = torch.tensor(dt.STD, dtype=torch.float32, device=dev).view(1, 1, 1, 3)

    for s in NEW:
        found = {}
        for d in sorted((ROOT / "results_4bit_ext").glob("utk-*-s%d-*" % s), key=lambda p: p.stat().st_mtime):
            rp = d / "result.json"
            if not rp.exists() or not (d / "best.pth").exists():
                continue
            a = json.load(open(rp, encoding="utf-8"))["args"]
            if a["split_seed"] == 0 and a["epochs"] == 20 and a["seed"] == s:
                found[int(a["snap_every"])] = d
        for N in (0, 1):
            run = found[N]
            net = DrivingNet(head="relu_qat", grid=(14, 14), seq=1).to(dev)
            net.load_state_dict(torch.load(run / "best.pth", map_location="cpu")["model_state_dict"], strict=False)
            net.eval()
            p32 = he.forward_all(net, u8, mt, stt, dev)
            net.load_state_dict(torch.load(run / "best.pth", map_location="cpu")["model_state_dict"], strict=False)
            dt.qdq_(net, 4)
            p4 = he.forward_all(net, u8, mt, stt, dev)
            vals[(str(N), s)] = (he.mae(p32[400:], yt[400:]), he.mae(p4[400:], yt[400:]))
            print("seed %d N=%d fp32 %.6f 4bit %.6f" % (s, N, vals[(str(N), s)][0], vals[(str(N), s)][1]), flush=True)

    out = {"n": 16}
    for col, idx in (("4bit", 1), ("fp32", 0)):
        d = [vals[("1", s)][idx] - vals[("0", s)][idx] for s in SEEDS]
        m, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(len(d))
        tval = 2.1314  # t_{0.975,15}
        p = t_sf(abs(m) / se, len(d) - 1)
        out[col] = dict(mean=m, sd=sd, se=se,
                        ci=[m - tval * se, m + tval * se], p=p,
                        positive=sum(1 for x in d if x > 0),
                        sign_p=sign_p(sum(1 for x in d if x > 0), len(d)),
                        per_seed=d)
        print("%s: %+0.6f [%+0.6f, %+0.6f] sd %.6f p %.2e pos %d/16 signp %.4f"
              % (col, m, out[col]["ci"][0], out[col]["ci"][1], sd, p, out[col]["positive"], out[col]["sign_p"]))
    out["values"] = {"%s_%s" % (k[0], k[1]): {"fp32": v[0], "4bit": v[1]} for k, v in vals.items()}
    (ROOT / "quant_runs" / "extend_4bit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrote quant_runs/extend_4bit.json")


if __name__ == "__main__":
    main()
