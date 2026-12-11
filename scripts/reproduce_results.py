"""Run every benchmark, then summaries and figures.

    python scripts/reproduce_results.py --quick   # minutes, synthetic data, results/quick/
    python scripts/reproduce_results.py           # full run behind the report (needs FiQA)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ["correctness", "operation_profiling", "scalability", "packing_efficiency",
             "parameter_sensitivity"]
REAL = ["dimension_tradeoff", "end_to_end"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*", help="subset of benchmark names")
    args = parser.parse_args()
    config = ROOT / "configs" / ("quick_benchmark.yaml" if args.quick else "full_benchmark.yaml")
    steps = args.only or (SYNTHETIC if args.quick else SYNTHETIC + REAL)
    steps = list(steps) + ([] if args.only else ["summarize"] + ([] if args.quick else ["generate_figures"]))
    for step in steps:
        t0 = time.time()
        subprocess.run([sys.executable, str(ROOT / "benchmarks" / f"{step}.py"), "--config", str(config)],
                       check=True, cwd=ROOT)
        print(f"== {step}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
