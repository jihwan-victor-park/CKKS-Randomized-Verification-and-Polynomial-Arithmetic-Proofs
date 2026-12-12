"""Run the Groth16 benchmark sweep: one process per (circuit, N, Q) so peak RSS is per config.

    python experiments/polynomial_proof/scripts/run_snark_bench.py [--reps 5] [--quick]

Writes experiments/polynomial_proof/results/snark_bench.csv and snark_bench.env.json.
Educational parameters only; the Groth16 setup is a local development setup.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS = ROOT / "circuits"
RESULTS = ROOT / "results"
ENV = {**os.environ, "GOPROXY": "off", "GOFLAGS": "-mod=mod"}

FULL = ([("polymul", n, "17") for n in (4, 8, 16, 32, 64, 128, 256, 512)]
        + [("polymul", n, "32") for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024)]
        + [("ctptmul", n, "32") for n in (4, 8, 16, 32, 64, 128, 256)])
QUICK = [("polymul", n, "32") for n in (4, 16, 64)] + [("ctptmul", 16, "32")]


def run(cmd: list[str], **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=ENV, **kw).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="small smoke sweep, separate output file")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    name = "snark_bench_quick" if args.quick else "snark_bench"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "bench"
        run(["go", "build", "-o", str(binary), "./cmd/bench"], cwd=CIRCUITS)
        rows = [run([str(binary), "-header"]).strip()]
        for circuit, n, q in (QUICK if args.quick else FULL):
            t0 = time.time()
            row = run([str(binary), "-circuit", circuit, "-n", str(n), "-q", q,
                       "-reps", str(args.reps)]).strip()
            rows.append(row)
            print(f"{circuit:8s} N={n:5d} q={q}  {time.time() - t0:6.1f}s  {row}", flush=True)
            (RESULTS / f"{name}.csv").write_text("\n".join(rows) + "\n")  # keep partial results

    mods = run(["go", "list", "-m", "github.com/consensys/gnark", "github.com/consensys/gnark-crypto"],
               cwd=CIRCUITS).split("\n")
    env = {"go": run(["go", "version"]).strip(), "modules": [m for m in mods if m],
           "machine": platform.machine(), "platform": platform.platform(),
           "cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
           "reps": args.reps, "curve": "BN254", "backend": "groth16 (dev setup, not a ceremony)",
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (RESULTS / f"{name}.env.json").write_text(json.dumps(env, indent=1) + "\n")


if __name__ == "__main__":
    main()
