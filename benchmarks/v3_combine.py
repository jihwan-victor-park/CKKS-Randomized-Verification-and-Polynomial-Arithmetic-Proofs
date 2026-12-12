"""Combine architecture runs according to the rule fixed in v1: a rerun replaces the original
only if it is steadier (lower IQR/median of latency for every architecture it reran).

The first full run (architectures.csv) is kept unchanged. Its FiQA rows were measured while the
machine was swapping heavily (33.5 of 34.8 GB swap in use, battery power, load ~4.8): the
provider held ~2.1 GB of PIR plaintexts in the same process that answered A/B/C queries. FiQA was
therefore rerun in two passes, A/B/C without PIR state and D alone. The decision and the
statistics are written to architectures_combined.json.

    python benchmarks/v3_combine.py
"""

from __future__ import annotations

import json
import shutil

import pandas as pd

from v3_common import RAW


def steadiness(df: pd.DataFrame) -> dict:
    g = df.groupby(["arch", "dimension"]).latency_ms
    return {f"{a}@{d}": float((g.quantile(0.75) - g.quantile(0.25))[(a, d)] / g.median()[(a, d)])
            for a, d in g.median().index}


def main() -> None:
    original = pd.read_csv(RAW / "architectures.csv")
    rerun = pd.concat([pd.read_csv(RAW / "architectures_fiqa_rerun_abc.csv"),
                       pd.read_csv(RAW / "architectures_fiqa_rerun_d.csv")])
    orig_fiqa = original[original.corpus == "fiqa"]
    s_orig, s_new = steadiness(orig_fiqa), steadiness(rerun)
    use_rerun = all(s_new[k] < s_orig[k] for k in s_new)
    keep = original[original.corpus != "fiqa"].assign(source_run="full_run_1")
    fiqa = (rerun.assign(source_run="fiqa_rerun_split_passes") if use_rerun
            else orig_fiqa.assign(source_run="full_run_1"))
    combined = pd.concat([keep, fiqa], ignore_index=True)
    combined.to_csv(RAW / "architectures_combined.csv", index=False)
    (RAW / "other_runs").mkdir(exist_ok=True)
    shutil.copy(RAW / "architectures.csv", RAW / "other_runs" / "architectures_full_run_1.csv")
    (RAW / "architectures_combined.json").write_text(json.dumps({
        "rule": "rerun replaces original only if IQR/median is lower for every rerun architecture",
        "fiqa_original_iqr_over_median": s_orig, "fiqa_rerun_iqr_over_median": s_new,
        "used": "rerun" if use_rerun else "original"}, indent=2))
    print(json.dumps({"used": "rerun" if use_rerun else "original", "orig": s_orig, "rerun": s_new}, indent=1))


if __name__ == "__main__":
    main()
