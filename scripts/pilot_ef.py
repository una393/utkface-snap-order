"""EF pilot: error-feedback projection at N = 1, five epochs, go/no-go only.

Hypothesis under test: if the cost of in-place projection is the information the
nearest-rounding write destroys, then carrying the rounding residual forward
(error feedback, EF) should recover most of it, exactly as stochastic rounding
does. If EF lands near projection off while nearest rounding does not, the
mechanism story gets a second, deterministic control; if it does not, the
stochastic-rounding result is about unbiasedness rather than about lost
information, and the mechanism section stays as it is.

Arms: off (snap-every 0), nearest (N = 1), sr (N = 1, stochastic rounding),
ef (N = 1, error feedback). One seed, split_seed 0, relu_qat head, five epochs.
Outputs go to results_pilot/ so the deploy_table globs over results/ never see them.

    python scripts/pilot_ef.py --arm ef --epochs 5
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train as T                                        # noqa: E402
from data.utkface import scan, split_random              # noqa: E402
from models.net import DrivingNet                        # noqa: E402
import deploy_table as dt                                # noqa: E402
import heldout_eval as he                                # noqa: E402

_RESID: dict[int, torch.Tensor] = {}


def sr_snap_weights_(model: nn.Module, bits: int = 8) -> float:
    """Stochastic rounding, identical grid to quant.qat.snap_weights_."""
    qmax = 2 ** (bits - 1) - 1
    num = den = 0.0
    with torch.no_grad():
        for m in model.modules():
            if not isinstance(m, (nn.Linear, nn.Conv2d)):
                continue
            w = m.weight.data
            flat = w.reshape(w.shape[0], -1)
            scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
            x = flat / scale
            r = torch.rand_like(x)
            q = (torch.sign(x) * torch.floor(x.abs() + r)).clamp(-qmax - 1, qmax) * scale
            num += (q - flat).pow(2).sum().item()
            den += flat.pow(2).sum().item()
            m.weight.data = q.reshape(w.shape)
    return (num / den) ** 0.5 if den else 0.0


def ef_snap_weights_(model: nn.Module, bits: int = 8) -> float:
    """Error-feedback projection: project w + r, carry r = w + r - Q(w + r)."""
    qmax = 2 ** (bits - 1) - 1
    num = den = 0.0
    with torch.no_grad():
        for m in model.modules():
            if not isinstance(m, (nn.Linear, nn.Conv2d)):
                continue
            w = m.weight.data
            key = id(m)
            r = _RESID.get(key)
            if r is None or r.shape != w.shape or r.device != w.device:
                r = torch.zeros_like(w)
            shifted = w + r
            flat = shifted.reshape(w.shape[0], -1)
            scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
            q = (flat / scale).round().clamp(-qmax - 1, qmax) * scale
            _RESID[key] = (flat - q).reshape(w.shape)
            num += (q - flat).pow(2).sum().item()
            den += flat.pow(2).sum().item()
            m.weight.data = q.reshape(w.shape)
    return (num / den) ** 0.5 if den else 0.0


def newest_run(root: Path) -> Path:
    runs = sorted(root.glob("utk-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no run under %s" % root)
    return runs[-1]


def evaluate(run: Path, seed: int) -> tuple[float, float, float, float]:
    recs = scan("D:/data/utkface/UTKFace")
    first, mon, held, val, mon_names, inter = he.build_views(recs, 0)
    arr = np.load("data/utkface_raw224.npy", mmap_mode="r")
    u8 = he.gather(arr, first + held)
    yt = np.array([float(r["target"]) for r in first + held])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_t = torch.tensor(dt.MEAN, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    std_t = torch.tensor(dt.STD, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    net = DrivingNet(head="relu_qat", grid=(14, 14), seq=1).to(dev)
    ck = torch.load(run / "best.pth", map_location="cpu")
    net.load_state_dict(ck["model_state_dict"], strict=False)
    net.eval()
    base = {k: v.detach().clone() for k, v in net.state_dict().items()}
    p32 = he.forward_all(net, u8, mean_t, std_t, dev)
    fp32_400, fp32_1556 = he.mae(p32[:400], yt[:400]), he.mae(p32[400:], yt[400:])
    net.load_state_dict(base, strict=False)
    dt.qdq_(net, 8)
    p8 = he.forward_all(net, u8, mean_t, std_t, dev)
    q8_400, q8_1556 = he.mae(p8[:400], yt[:400]), he.mae(p8[400:], yt[400:])
    return fp32_400, q8_400, fp32_1556, q8_1556


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["off", "nearest", "sr", "ef"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_pilot")
    ap.add_argument("--csv", default="quant_runs/pilot_ef.csv")
    a = ap.parse_args()

    if a.arm == "sr":
        T.snap_weights_ = sr_snap_weights_
    elif a.arm == "ef":
        T.snap_weights_ = ef_snap_weights_

    snap = 0 if a.arm == "off" else 1
    sys.argv = ["train.py", "--head", "relu_qat", "--ema-mode", "none",
                "--ema-decay", "0.99", "--snap-every", str(snap),
                "--epochs", str(a.epochs), "--batch-size", "64", "--lr", "1e-4",
                "--seed", str(a.seed), "--split-seed", "0", "--amp",
                "--grad-clip", "1.0", "--raw", "data/utkface_raw224.npy",
                "--out", a.out, "--val-windows", "2000", "--workers", "8"]
    T.main()

    run = newest_run(ROOT / a.out)
    fp32_400, q8_400, fp32_1556, q8_1556 = evaluate(run, a.seed)
    row = dict(arm=a.arm, epochs=a.epochs, seed=a.seed, run=run.name,
               mae_fp32_400="%.6f" % fp32_400, mae_8_400="%.6f" % q8_400,
               mae_fp32_1556="%.6f" % fp32_1556, mae_8_1556="%.6f" % q8_1556)
    path = ROOT / a.csv
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("PILOT %-7s fp32 %.6f (400) %.6f (1556)  -> %s"
          % (a.arm, fp32_400, fp32_1556, path))


if __name__ == "__main__":
    main()
