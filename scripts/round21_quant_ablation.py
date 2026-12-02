#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Controlled three-level quantization ablation for the vendor-chain cost (M4).

Same five checkpoints, same 100 calibration images (split_random(...,0.15,0)[1][:100])
and same 200 test images (npu_quant/test_set.json rows[0:200]) as the vendor chain.

Levels per checkpoint:
  0 FP32
  1 weights only: per-output-channel symmetric 8-bit (the training grid)
  2 weights + activations: per-tensor 8-bit on every Conv2d/Linear input and the input image
  3 weights + activations + unary: level 2 plus per-tensor 8-bit on every ReLU/GELU/Sigmoid
    output (the ops the compiler lowers to b30.lut)

This is a PyTorch simulation, not the hbdk chain: it isolates which tensor class adds the
error under one calibration scheme. The vendor chain's own +0.0034-0.0042 readings remain
the deployment numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import deploy_table as dt                       # noqa: E402
from data.transforms import preprocess          # noqa: E402
from data.utkface import scan, split_random     # noqa: E402
from models.net import DrivingNet               # noqa: E402

DATA = "D:/data/utkface/UTKFace"
TEST_SET = Path("npu_quant/test_set.json")
OUT_JSON = Path("quant_runs/quant_ablation.json")
OUT_MD = Path("quant_runs/quant_ablation.md")
UNARY = (nn.ReLU, nn.GELU, nn.Sigmoid, nn.SiLU, nn.Tanh)
# The GELU and bilinear-GLU checkpoints used by the vendor chain were removed with the
# archived paper-1 runs; only the three ReLU-QAT vendor checkpoints remain. The ablation
# therefore covers the ReLU-QAT head (the one with the largest reported chain cost).
CASES = [
    ("relu_qat N=1", "relu_qat", "results/utk-relu_qat-after_snap-s0-1793005531", "ema_state_dict", 0.0756),
    ("relu_qat N=20", "relu_qat", "results/utk-relu_qat-after_snap-s0-1793033217", "ema_state_dict", 0.0605),
    ("projection off", "relu_qat", "results/utk-relu_qat-none-s0-1793111850", "model_state_dict", None),
]


def build(head: str, run: str, key: str) -> DrivingNet:
    net = DrivingNet(head=head, grid=(14, 14), seq=1, pretrained=False)
    ck = torch.load(ROOT / run / "best.pth", map_location="cpu", weights_only=False)
    sd = ck[key]
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit("%s: state_dict mismatch %s %s" % (run, missing, unexpected))
    net.eval()
    return net


def load_images(rows):
    by_row = {r["row"]: r for r in scan(DATA)}
    xs = []
    for row in rows:
        x = preprocess(Image.open(by_row[row]["path"]))
        xs.append(x.numpy().astype(np.float32)[None, None])
    return np.stack(xs)


def sites(net: DrivingNet):
    lin = [(n, m) for n, m in net.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    una = [(n, m) for n, m in net.named_modules() if isinstance(m, UNARY)]
    return lin, una


def collect(net, xs, extra_sites, percentile):
    lin, una = sites(net)
    amax = {}

    def upd(key, t):
        v = float(t.detach().abs().max())
        amax[key] = max(amax.get(key, 0.0), v)

    hs = []
    for n, m in lin:
        hs.append(m.register_forward_pre_hook(lambda mod, inp, n=n: upd("in:" + n, inp[0])))
    if extra_sites:
        for n, m in una:
            hs.append(m.register_forward_hook(lambda mod, inp, out, n=n: upd("out:" + n, out)))
    with torch.no_grad():
        for x in xs:
            upd("input", torch.from_numpy(x))
            net(torch.from_numpy(x))
    for h in hs:
        h.remove()
    return amax


def quant(t, amax, percentile):
    if percentile >= 100.0:
        a = float(t.detach().abs().max())
    else:
        a = float(torch.quantile(t.detach().abs().flatten().float(), percentile / 100.0))
    a = max(a, 1e-8)
    s = a / 127.0
    return (t / s).round().clamp(-128, 127) * s


def evaluate(net, xs, amax, level, percentile):
    """level: 0 fp32, 1 weights, 2 +activations, 3 +unary."""
    lin, una = sites(net)
    target = {}
    if level >= 2:
        for n, _ in lin:
            target["in:" + n] = "lin"
    if level >= 3:
        for n, _ in una:
            target["out:" + n] = "una"
    hs = []
    if level >= 2:
        for n, m in lin:
            key = "in:" + n
            hs.append(m.register_forward_pre_hook(
                lambda mod, inp, k=key: (quant(inp[0], amax[k], percentile),) + tuple(inp[1:])))
    if level >= 3:
        for n, m in una:
            key = "out:" + n
            hs.append(m.register_forward_hook(
                lambda mod, inp, out, k=key: quant(out, amax[k], percentile)))
    preds = []
    with torch.no_grad():
        for x in xs:
            xt = torch.from_numpy(x)
            if level >= 2:
                xt = quant(xt, amax["input"], percentile)
            preds.append(float(net(xt).flatten()[0]))
    for h in hs:
        h.remove()
    return np.array(preds, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--percentile", type=float, default=100.0,
                    help="100 = min-max; otherwise per-tensor percentile of |x|")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap test images")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    ts = json.loads(TEST_SET.read_text())
    rows, targets = ts["rows"][:200], np.array(ts["targets"][:200], dtype=np.float64)
    if a.limit:
        rows, targets = rows[:a.limit], targets[:a.limit]
    recs = scan(DATA)
    _, val = split_random(recs, 0.15, 0)
    calib_rows = [r["row"] for r in val[:100]]
    calib = load_images(calib_rows)
    test = load_images(rows)
    print("calib", calib.shape, "test", test.shape, flush=True)

    out = {"meta": {"script": "scripts/round21_quant_ablation.py", "percentile": a.percentile,
                    "note": "PyTorch simulation, not the hbdk chain; same checkpoints/calib/test as the vendor chain",
                    "levels": {0: "FP32", 1: "weights only", 2: "weights + activations",
                               3: "weights + activations + unary outputs"}},
           "cases": {}}
    for label, head, run, key, vendor_fp32 in CASES:
        net = build(head, run, key)
        amax = collect(net, calib, extra_sites=True, percentile=a.percentile)
        maes, preds_all = {}, {}
        for lvl in (0, 1, 2, 3):
            n2 = build(head, run, key)
            if lvl >= 1:
                dt.qdq_(n2, 8)
            p = evaluate(n2, test, amax, lvl, a.percentile)
            preds_all[lvl] = p
            maes[lvl] = float(np.abs(p - targets).mean())
            print("%-18s L%d %.6f" % (label, lvl, maes[lvl]), flush=True)
            del n2
        case = {"head": head, "run": run, "vendor_fp32_mae": vendor_fp32,
                "mae": {str(k): v for k, v in maes.items()}, "n": len(targets)}
        for lvl in (1, 2, 3):
            d = np.abs(preds_all[lvl] - targets) - np.abs(preds_all[0] - targets)
            case["delta_" + str(lvl)] = {
                "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                "lo": float(d.mean() - 1.972 * d.std(ddof=1) / math.sqrt(len(d))),
                "hi": float(d.mean() + 1.972 * d.std(ddof=1) / math.sqrt(len(d)))}
        out["cases"][label] = case
        del net
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# Quantization ablation (PyTorch simulation)", "",
             "Percentile: %.1f; same checkpoints, 100 calibration images and 200 test images as the vendor chain." % a.percentile, "",
             "| model | FP32 | W | W+A | W+A+LUT | vendor FP32 |",
             "|---|---|---|---|---|---|"]
    for label, c in out["cases"].items():
        m = c["mae"]
        v = c["vendor_fp32_mae"]
        lines.append("| %s | %.4f | %.4f | %.4f | %.4f | %s |" %
                     (label, m["0"], m["1"], m["2"], m["3"], "-" if v is None else "%.4f" % v))
    lines.append("")
    lines.append("Paired deltas vs FP32 (95 % CI over the 200 images):")
    for label, c in out["cases"].items():
        for lvl, name in ((1, "W"), (2, "W+A"), (3, "W+A+LUT")):
            d = c["delta_" + str(lvl)]
            lines.append("- %s %s: %+0.6f [%+0.6f, %+0.6f]" % (label, name, d["mean"], d["lo"], d["hi"]))
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
