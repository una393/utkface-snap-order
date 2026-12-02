"""Measure the four fidelity metrics of Proposition 2 on the six checkpoints.

Weight-space rows: eps (relative L2), raw cosine, centered cosine, the value each
prints at four decimals, and the radius each metric tolerates before its printed
value can move (h/2, sqrt(h), kappa*sqrt(h/4)). Output-space row: the model is run
on the 400-image deployment subset, quantized at export, and the centered cosine
of the prediction vectors is reported together with eta, the effective relative
Lipschitz factor L = eta/eps, and the output radius kappa_out*sqrt(h/4)/L.

    python scripts/metric_radii.py
"""
from __future__ import annotations

import json
import math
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

H = 1e-4
PRESET = [
    dict(label="live@1", run="results/utk-relu_qat-none-s1-1793445602", key="model_state_dict", bits=8),
    dict(label="live@20", run="results/utk-relu_qat-none-s0-1793030915", key="model_state_dict", bits=8),
    dict(label="ema_before@20", run="results/utk-relu_qat-before_snap-s0-1793032011", key="ema_state_dict", bits=8),
    dict(label="ema_after@20", run="results/utk-relu_qat-after_snap-s0-1793033217", key="ema_state_dict", bits=8),
    dict(label="projection off", run="results/utk-relu_qat-none-s0-1793111850", key="model_state_dict", bits=8),
    dict(label="4 bit export", run="results/utk-relu_qat-before_snap-s0-1793032011", key="ema_state_dict", bits=4),
]


def qdq(w: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    s = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    return ((flat / s).round().clamp(-qmax - 1, qmax) * s).reshape(w.shape)


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def main() -> None:
    recs = scan("D:/data/utkface/UTKFace")
    first, mon, held, val, mon_names, inter = he.build_views(recs, 0)
    arr = np.load(ROOT / "data/utkface_raw224.npy", mmap_mode="r")
    u8 = he.gather(arr, first)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_t = torch.tensor(dt.MEAN, dtype=torch.float32, device=dev).view(1, 1, 1, 3)
    std_t = torch.tensor(dt.STD, dtype=torch.float32, device=dev).view(1, 1, 1, 3)

    rows = []
    for p in PRESET:
        ck = torch.load(ROOT / p["run"] / "best.pth", map_location="cpu")[p["key"]]
        w, q = [], []
        for k, v in ck.items():
            if k.endswith(".weight") and v.dim() in (2, 4) and "norm" not in k:
                w.append(v.double().flatten())
                q.append(qdq(v.float(), p["bits"]).double().flatten())
        W, Q = torch.cat(w), torch.cat(q)
        eps = float((Q - W).norm() / W.norm())
        raw = cos(W, Q)
        Wc, Qc = W - W.mean(), Q - Q.mean()
        kappa = float(Wc.norm() / W.norm())
        cen = cos(Wc, Qc)

        net = DrivingNet(head="relu_qat", grid=(14, 14), seq=1).to(dev)
        net.load_state_dict(ck, strict=False)
        net.eval()
        p32 = torch.tensor(he.forward_all(net, u8, mean_t, std_t, dev)).double()
        net.load_state_dict(ck, strict=False)
        dt.qdq_(net, p["bits"])
        p8 = torch.tensor(he.forward_all(net, u8, mean_t, std_t, dev)).double()
        eta = float((p8 - p32).norm() / p32.norm())
        p32c, p8c = p32 - p32.mean(), p8 - p8.mean()
        out_cen = cos(p32c, p8c)
        kappa_out = float(p32c.norm() / p32.norm())
        L = eta / eps if eps > 0 else float("nan")

        rows.append(dict(
            label=p["label"], bits=p["bits"], eps=eps, kappa=kappa,
            raw_cosine=raw, centered_cosine=cen,
            raw_printed=round(raw, 4), centered_printed=round(cen, 4), l2_printed=round(eps, 4),
            radius_l2=H / 2, radius_raw=math.sqrt(H), radius_centered=kappa * math.sqrt(H / 4),
            eta=eta, output_centered=out_cen, output_printed=round(out_cen, 4),
            kappa_out=kappa_out, L=L,
            radius_output=kappa_out * math.sqrt(H / 4) / L if L else float("nan"),
        ))
    out = ROOT / "quant_runs" / "metric_radii.json"
    out.write_text(json.dumps(dict(decimals=4, rows=rows), indent=1) + "\n", encoding="utf-8")
    print("%-15s %9s %10s %10s %10s %10s %10s" %
          ("checkpoint", "eps", "raw", "centered", "l2", "eta", "out-cen"))
    for r in rows:
        print("%-15s %9.3e %10.7f %10.7f %10.4f %10.3e %10.7f"
              % (r["label"], r["eps"], r["raw_cosine"], r["centered_cosine"],
                 r["eps"], r["eta"], r["output_centered"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
