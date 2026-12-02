"""Run the four remaining CIFAR arms on the clean 5,000-image split.

The two endpoint arms (live@1, live@inf) already have clean-split runs listed in
logs/cifar_clean_runs.jsonl. This script adds live@5, live@20, ema_after@20 and
ste@1, eight seeds each, into results_cifar_clean/ (a separate directory, so the
test-selected runs in results/ keep their keys). Resumable: completed (arm, seed)
pairs are read from logs/cifar_clean_runs_rest.jsonl and skipped.

    python scripts/run_cifar_clean_rest.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "logs" / "cifar_clean_runs_rest.jsonl"
OUT = ROOT / "results_cifar_clean"

ARMS = [
    dict(arm="live@5", snap=5, ema="none", quant="overwrite"),
    dict(arm="live@20", snap=20, ema="none", quant="overwrite"),
    dict(arm="ema_after@20", snap=20, ema="after_snap", quant="overwrite"),
    dict(arm="ste@1", snap=1, ema="none", quant="ste"),
]


def done() -> set[tuple[str, int]]:
    if not STATE.exists():
        return set()
    out = set()
    for line in STATE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.add((r["arm"], int(r["seed"])))
    return out


def main() -> None:
    have = done()
    OUT.mkdir(exist_ok=True)
    total = len(ARMS) * 8
    k = 0
    for a in ARMS:
        for seed in range(8):
            k += 1
            if (a["arm"], seed) in have:
                print("[%d/%d] skip %s seed %d" % (k, total, a["arm"], seed), flush=True)
                continue
            print("[%d/%d] %s seed %d" % (k, total, a["arm"], seed), flush=True)
            t0 = time.time()
            base = [sys.executable, "train.py", "--dataset", "cifar10", "--arch", "resnet",
                    "--epochs", "60", "--lr", "3e-3", "--batch-size", "128",
                    "--cifar-val", "5000", "--seed", str(seed), "--amp",
                    "--grad-clip", "1.0",
                    "--snap-every", str(a["snap"]), "--ema-mode", a["ema"],
                    "--quant-mode", a["quant"], "--out", str(OUT)]
            got = None
            for workers, timeout in (("4", 2700), ("0", None)):
                before = {p.name for p in OUT.glob("cifar-*")}
                cmd = base + ["--workers", workers]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                       errors="replace", timeout=timeout)
                    err = (r.stderr or "")[-300:] if r.returncode else ""
                except subprocess.TimeoutExpired:
                    r, err = None, "timeout after %ds" % timeout
                new = sorted({p.name for p in OUT.glob("cifar-*")} - before)
                if r is not None and r.returncode == 0 and new:
                    got = new[0]
                    break
                print("  attempt workers=%s failed (%s); cleaning up" % (workers, err.replace("\n", " ")[-160:]), flush=True)
                for stale in new:
                    shutil.rmtree(OUT / stale, ignore_errors=True)
            if not got:
                print("FAILED", a["arm"], seed, flush=True)
                sys.exit(1)
            d = OUT / got
            with open(STATE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"arm": a["arm"], "seed": seed, "dir": str(d)}) + "\n")
            print("  -> %s  %.1f min" % (got, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
