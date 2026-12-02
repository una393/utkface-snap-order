"""Apply rule 1 to public torchvision checkpoints.

These are external objects for the adjudicator: the weights are public ImageNet
checkpoints, not checkpoints trained in this repository.  The script quantizes
every Conv2d/Linear weight with the same per-output-channel symmetric int8 rule
used in the paper, computes the weight-space residuals, and passes each report
to ``protocol_check.rule1_fidelity``.

    python scripts/external_rule1.py --out quant_runs/external_rule1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.protocol_check import rule1_fidelity  # noqa: E402

MODELS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}


def quantize_dequantize(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    q = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1).clamp_min(1e-12) / q
    shape = (w.shape[0],) + (1,) * (w.ndim - 1)
    qv = torch.round(flat / scale[:, None]).clamp(-q - 1, q)
    return (qv * scale[:, None]).reshape_as(w)


def evaluate(name: str, bits: int) -> dict:
    factory, weights = MODELS[name]
    model = factory(weights=weights).eval()
    pairs = []
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if p.ndim >= 2:
                pairs.append((pname, p.detach().reshape(-1),
                              quantize_dequantize(p.detach(), bits).reshape(-1)))

    w = torch.cat([a for _, a, _ in pairs])
    wh = torch.cat([b for _, _, b in pairs])
    rho = float(torch.linalg.vector_norm(w - wh) / torch.linalg.vector_norm(w))
    wc = w - w.mean()
    whc = wh - wh.mean()
    kappa = float(torch.linalg.vector_norm(wc) / torch.linalg.vector_norm(w))
    rho_c = float(torch.linalg.vector_norm(wc - whc) / torch.linalg.vector_norm(w))

    report = {
        "schema": "deployment-fidelity-report/1.0",
        "object": {
            "checkpoint": f"torchvision {name} IMAGENET1K_V1",
            "source": weights.url,
            "tensors": [n for n, _, _ in pairs],
            "note": "public ImageNet checkpoint; weights re-quantized by this script",
        },
        "quantizers": {
            "training": {"operator": "per-output-channel-symmetric", "bits": bits, "rounding": "nearest"},
            "deployment": {"operator": "per-output-channel-symmetric", "bits": bits, "rounding": "nearest"},
        },
        "fidelity": {"rho": rho, "rho_centered": rho_c, "kappa": kappa,
                      "decimals": 4, "n": 1, "noise_floor": 0.0},
    }
    return {"name": name, "report": report, "verdict": rule1_fidelity(report)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="quant_runs/external_rule1.json")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=sorted(MODELS))
    args = ap.parse_args()

    runs = [evaluate(name, args.bits) for name in args.models]
    out = {"schema": "deployment-fidelity-external/1.0", "runs": runs}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in runs:
        d = r["verdict"]["details"]
        print(f'{r["name"]:8s} rho={d["rho"]:.5f} radius={d["sharp_tau"]:.5f} '
              f'verdict={r["verdict"]["status"]}')
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
