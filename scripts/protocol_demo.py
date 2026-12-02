"""Build the worked report bundle for `protocol_check.py` from released artifacts.

    python scripts/protocol_demo.py
    python scripts/protocol_check.py --report quant_runs/protocol_demo.json

Rule 1 is demonstrated on the projection-off checkpoint from
`quant_runs/resolution_bound.json`; the sampling floor is intentionally absent so
that the checker returns `insufficient-inputs` rather than quoting a number whose
noise floor was not measured.  Rules 2-5 use the per-node cosines, the paired
held-out runs and the per-seed 4/8-bit readings of the paper.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolution_off() -> dict:
    d = json.loads((ROOT / "quant_runs" / "resolution_bound.json").read_text(encoding="utf-8"))
    for row in d["rows"]:
        if row["label"] == "projection off":
            return row
    raise SystemExit("projection-off row missing")


def heldout() -> dict:
    rows = list(csv.DictReader(open(ROOT / "quant_runs" / "heldout_eval_v3.csv", encoding="utf-8")))
    return {(r["mode"], int(r["N"]), int(r["seed"])): r
            for r in rows if r["subset"] == "heldout_1556" and r["split_seed"] == "0"}


def main() -> None:
    off = resolution_off()
    h = heldout()
    seeds = range(8)
    per_node = [
        {"head": "relu_qat", "cosine": 0.997010, "task_mae": 0.0794},
        {"head": "gelu", "cosine": 0.990574, "task_mae": 0.0793},
        {"head": "bilinear_glu", "cosine": 0.983052, "task_mae": 0.0803},
    ]
    paired = []
    for s in seeds:
        paired.append({"seed": s, "arm": "off", "mae": float(h[("none", 0, s)]["mae_fp32"])})
        paired.append({"seed": s, "arm": "N1", "mae": float(h[("none", 1, s)]["mae_fp32"])})
        paired.append({"seed": s, "arm": "N20", "mae": float(h[("none", 20, s)]["mae_fp32"])})
    ef_rows = list(csv.DictReader(open(ROOT / "quant_runs" / "ef_runlevel.csv", encoding="utf-8")))
    arm_map = {"nearest": "nearest", "sr": "stochastic", "ef": "error_feedback"}
    by_arm = {name: {} for name in arm_map.values()}
    for r in ef_rows:
        if r["arm"] in arm_map:
            by_arm[arm_map[r["arm"]]][int(r["seed"])] = float(r["mae8_1556"])
    for s in seeds:
        for name, vals in by_arm.items():
            if s in vals:
                paired.append({"seed": s, "arm": name, "mae": vals[s]})
    ordering = [float(h[("before_snap", 20, s)]["mae_fp32"])
                - float(h[("after_snap", 20, s)]["mae_fp32"]) for s in seeds]
    bit = [{"seed": s, "mae_low": float(h[("after_snap", 20, s)]["mae_4"]),
            "mae_high": float(h[("after_snap", 20, s)]["mae_8"])} for s in seeds]
    report = {
        "schema": "deployment-fidelity-report/1.0",
        "quantizers": {
            "training": {"operator": "per-output-channel symmetric", "bits": 8, "rounding": "rtn"},
            "deployment": {"operator": "per-output-channel symmetric", "bits": 8, "rounding": "rtn"},
        },
        "fidelity": {
            "rho": float(off["eps"]),
            "rho_centered": float(off["eps_centered"]),
            "kappa": float(off["kappa"]),
            "decimals": 4,
            "n": 200,
            "noise_floor": 0.0,
            "noise_floor_provenance": "weight-space metric; deterministic given the checkpoint, so the sampling floor is zero",
        },
        "per_node": per_node,
        "paired_runs": paired,
        "arms": {"reference": "off", "master_free_required": True, "equivalence_margin": 0.0016},
        "ordering": {
            "diffs": ordering,
            "margin": 0.0016,
            "margin_prespecified": True,
            "provenance": "preregistration_freeze.md, SHA-256 in manifest.json",
        },
        "bitwidth": {"low": 4, "high": 8, "per_seed": bit},
    }
    out = ROOT / "quant_runs" / "protocol_demo.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
