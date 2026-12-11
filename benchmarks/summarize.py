"""Aggregate results/raw/*.csv into results/summaries/. Missing inputs are skipped, loudly."""

import numpy as np
import pandas as pd

from common import ROOT, parse_config

LATENCY = ["server_eval_ms", "encryption_ms", "decryption_ms", "end_to_end_ms"]


def quantile(q):
    f = lambda x: x.quantile(q)
    f.__name__ = f"p{int(q * 100)}"
    return f


def latency_table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median and inter-quartile range of each latency, with the sample size."""
    grouped = df.groupby(keys, sort=False)
    out = grouped[LATENCY].agg(["median", quantile(0.25), quantile(0.75)])
    out.columns = ["_".join(c) for c in out.columns]
    out.insert(0, "n", grouped.size())
    extra = ["multiplication_count", "rotation_count", "addition_count", "result_ciphertext_count",
             "query_ciphertext_bytes", "result_ciphertext_bytes", "evaluation_key_bytes",
             "documents_per_second", "memory_rss_mb"]
    for column in extra:
        out[column] = grouped[column].median()
    for column in ("mae", "rmse", "max_error"):
        out[column] = grouped[column].max()
    out["topk_agreement"] = grouped["topk_agreement"].mean()
    return out.reset_index()


def paired_bootstrap(quality: pd.DataFrame, metric: str, seed: int, n: int = 10_000) -> pd.DataFrame:
    """Mean per dimension, its 95% CI, and the CI of the per-query difference from 768."""
    wide = quality.pivot(index="query_id", columns="original_dimension", values=metric)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(wide), size=(n, len(wide)))
    rows = []
    for dim in sorted(wide.columns, reverse=True):
        values = wide[dim].to_numpy()
        diff = values - wide[768].to_numpy()
        mean_ci = np.percentile(values[draws].mean(1), [2.5, 97.5])
        diff_ci = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        rows.append({"dimension": dim, "metric": metric, "mean": values.mean(), "ci_low": mean_ci[0],
                     "ci_high": mean_ci[1], "change_vs_768": diff.mean(), "change_ci_low": diff_ci[0],
                     "change_ci_high": diff_ci[1], "relative_change": diff.mean() / wide[768].mean(),
                     "queries": len(wide)})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = parse_config()
    base = ROOT / cfg.get("output", "results")
    out = base / "summaries"
    out.mkdir(parents=True, exist_ok=True)

    def load(name):
        path = base / "raw" / f"{name}.csv"
        if not path.exists():
            print(f"[summarize] SKIPPED: {path.relative_to(ROOT)} does not exist")
            return None
        return pd.read_csv(path)

    def write(df, name):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"[summarize] {name}.csv ({len(df)} rows)")

    if (df := load("correctness")) is not None:
        g = df.groupby(["method", "original_dimension"])
        write(g.agg(runs=("mae", "size"), mae=("mae", "mean"), rmse=("rmse", "mean"),
                    max_error=("max_error", "max"), min_topk_agreement=("topk_agreement", "min"))
              .reset_index(), "correctness")

    if (df := load("scalability")) is not None:
        table = latency_table(df, ["document_count", "method"])
        naive = table[table.method == "naive"].set_index("document_count")["server_eval_ms_median"]
        table["speedup_vs_naive"] = table.document_count.map(naive) / table.server_eval_ms_median
        rotations = table[table.method == "naive"].set_index("document_count")["multiplication_count"]
        table["operation_reduction"] = table.document_count.map(rotations) / table.multiplication_count
        write(table, "scalability")

    if (df := load("packing_efficiency")) is not None:
        table = latency_table(df, ["original_dimension", "method"])
        naive = table[table.method == "naive"].set_index("original_dimension")["server_eval_ms_median"]
        table["speedup_vs_naive"] = table.original_dimension.map(naive) / table.server_eval_ms_median
        shares = df.groupby(["original_dimension", "method"])[
            ["multiply_ms", "rescale_ms", "rotate_ms", "add_ms"]].median().reset_index()
        write(table.merge(shares, on=["original_dimension", "method"]), "packing_efficiency")

    if (df := load("parameter_sensitivity")) is not None:
        write(latency_table(df, ["ring_dimension", "modulus_bits", "method"]), "parameter_sensitivity")

    if (df := load("operation_profiling")) is not None:
        g = df.fillna({"level": ""}).groupby(["kind", "operation", "level"], sort=False)
        write(g.microseconds.agg(n="size", median="median", p25=quantile(0.25), p75=quantile(0.75))
              .reset_index(), "operation_profiling")

    if (df := load("retrieval_quality")) is not None:
        write(pd.concat([paired_bootstrap(df, m, cfg["seed"]) for m in
                         ("ndcg_at_10", "recall_at_10", "mrr_at_10", "topk_agreement_vs_768")]),
              "retrieval_quality")

    if (df := load("dimension_tradeoff")) is not None:
        table = latency_table(df, ["original_dimension", "method"])
        quality = df.groupby(["original_dimension", "method"])[["ndcg_at_10", "recall_at_10"]].mean()
        write(table.merge(quality.reset_index(), on=["original_dimension", "method"]), "dimension_tradeoff")

    if (df := load("end_to_end")) is not None:
        g = df.groupby(["document_count", "dimension", "method"], sort=False)
        columns = [c for c in df.columns if c.endswith("_ms") or c.endswith("_bytes")]
        table = g[columns].median().reset_index()
        table.insert(3, "n", g.size().to_numpy())
        table["total_ms_p25"] = g.total_ms.quantile(0.25).to_numpy()
        table["total_ms_p75"] = g.total_ms.quantile(0.75).to_numpy()
        write(table, "end_to_end")


if __name__ == "__main__":
    main()
