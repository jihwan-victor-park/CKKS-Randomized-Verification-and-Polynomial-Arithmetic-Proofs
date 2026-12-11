"""Draw every figure from results/. A figure whose data is missing is reported, not faked."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import ROOT, parse_config  # noqa: E402

# One color per method in every figure (palette checked for color-blind safety).
COLORS = {"naive": "#f47230", "packed": "#257de0", "diagonal": "#00b894", "plaintext": "#8a8a8a"}
MARKERS = {"naive": "s", "packed": "o", "diagonal": "D", "plaintext": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "lines.linewidth": 2,
    "lines.markersize": 6.5, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})

cfg = parse_config()
BASE = ROOT / cfg.get("output", "results")
FIGURES = BASE / "figures"


def summary(name: str) -> pd.DataFrame:
    return pd.read_csv(BASE / "summaries" / f"{name}.csv")


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"[figures] {name}")


def end_label(ax, x, y, text, dx=8, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=9, color=INK)


def line(ax, x, y, method, **kw):
    ax.plot(x, y, color=COLORS[method], marker=MARKERS[method], markeredgecolor="white",
            markeredgewidth=0.8, **kw)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.axis("off")

    def zone(x, w, title, sub, fill, edge):
        ax.add_patch(FancyBboxPatch((x, 2), w, 55, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, 53.2, title, ha="center", weight="bold", fontsize=11)
        ax.text(x + w / 2, 49.6, sub, ha="center", fontsize=8.5, color=MUTED)

    def box(x, y, w, h, text):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="white", ec="#bbbbbb", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8)

    def arrow(x0, y0, x1, y1, label=None):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.3})
        if label:
            ax.text((x0 + x1) / 2, y0 + 1.2, label, ha="center", va="bottom", fontsize=8.3)

    zone(1, 33, "Client (trusted)", "holds the secret key", "#eaf3fd", "#84b9f3")
    zone(62, 37, "Server (untrusted)", "never holds the secret key", "#f6f6f6", "#bbbbbb")
    for y, text in [(40, "Text query"), (31, "Local embedding model,\ntruncate, normalize"),
                    (22, "Pack and encrypt (CKKS)"), (5, "Decrypt, rank, show top-K")]:
        box(4, y, 27, 6.5, text)
    for y0, y1 in [(40, 37.5), (31, 28.5)]:
        arrow(17.5, y0, 17.5, y1)
    box(65, 37, 31, 8, "Public document embeddings\n(plaintext, packed offline)")
    box(65, 22, 31, 8.5, "Ciphertext × plaintext,\nrotate, add")
    box(65, 5, 31, 6.5, "Encrypted scores")
    arrow(80.5, 37, 80.5, 30.5)
    arrow(80.5, 22, 80.5, 11.5)
    arrow(31, 25.2, 65, 25.2, "encrypted query")
    ax.text(48, 21.6, "+ rotation keys (once)", ha="center", fontsize=8.3, color=MUTED)
    arrow(65, 8.2, 31, 8.2, "encrypted scores")
    save(fig, "fig1_architecture")


def fig2_scalability():
    df = summary("scalability")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for method, label in [("naive", "Naive CKKS"), ("packed", "Packed CKKS"),
                          ("diagonal", "Diagonal CKKS"), ("plaintext", "Plaintext (no privacy)")]:
        d = df[df.method == method]
        line(ax, d.document_count, d.server_eval_ms_median, method)
        end_label(ax, d.document_count.iloc[-1], d.server_eval_ms_median.iloc[-1], label)
    ax.set(xscale="log", yscale="log", xlabel="Documents searched", ylabel="Server time per query (ms)",
           title=f"Server time by database size (d = {cfg['scalability']['dimension']})")
    ax.set_xlim(right=df.document_count.max() * 1.3)
    save(fig, "fig2_scalability")


def fig3_speedup():
    df = summary("scalability")
    path = BASE / "raw" / "other_runs" / "scalability_rerun.csv"
    rerun = (pd.read_csv(path).pivot_table(index="document_count", columns="method", values="server_eval_ms",
                                           aggfunc="median") if path.exists() else pd.DataFrame())
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for method, label in [("packed", "Packed, measured"), ("diagonal", "Diagonal, measured")]:
        d = df[df.method == method]
        line(ax, d.document_count, d.speedup_vs_naive, method)
        end_label(ax, d.document_count.iloc[-1], d.speedup_vs_naive.iloc[-1], label)
        if len(rerun):
            ax.plot(rerun.index, rerun.naive / rerun[method], MARKERS[method], mfc="none", mew=1.4, ms=8,
                    color=COLORS[method])
    if len(rerun):
        ax.plot([], [], "o", mfc="none", mew=1.4, color=MUTED, label="Hollow: second run of the same benchmark")
    d = df[df.method == "packed"]
    ax.plot(d.document_count, d.operation_reduction, color=INK, ls=(0, (4, 3)), lw=1.3,
            label="Packed, theoretical (ratio of operation counts, not time)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="Documents searched",
           ylabel="Server speedup over naive CKKS (×)", title="Speedup over naive encrypted search")
    save(fig, "fig3_speedup")


def fig4_dimension_latency():
    df = summary("dimension_tradeoff")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for method, label in [("packed", "Packed"), ("diagonal", "Diagonal")]:
        d = df[df.method == method].sort_values("original_dimension")
        line(ax, d.original_dimension, d.server_eval_ms_median, method)
        end_label(ax, d.original_dimension.iloc[-1], d.server_eval_ms_median.iloc[-1], label)
        for x, y in zip(d.original_dimension, d.server_eval_ms_median):
            ax.annotate(f"{y:,.0f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    dims = sorted(df.original_dimension.unique())
    ax.set(xscale="log", yscale="log", ylim=(10, 20_000), xlabel="Embedding dimension",
           ylabel="Server time per query (ms)",
           title=f"Encrypted search time by dimension ({df_docs():,} documents)")
    ax.set_xticks(dims, dims)
    ax.minorticks_off()
    save(fig, "fig4_dimension_latency")


def df_docs() -> int:
    raw = pd.read_csv(BASE / "raw" / "dimension_tradeoff.csv", usecols=["document_count"])
    return int(raw.document_count.iloc[0])


def fig5_dimension_quality():
    df = summary("retrieval_quality")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for metric, label, color, marker, dy in [("recall_at_10", "Recall@10", "#257de0", "o", 9),
                                             ("ndcg_at_10", "nDCG@10", "#f47230", "s", -15)]:
        d = df[df.metric == metric].sort_values("dimension")
        ax.fill_between(d.dimension, d.ci_low, d.ci_high, color=color, alpha=0.13, lw=0)
        ax.plot(d.dimension, d["mean"], color=color, marker=marker, markeredgecolor="white")
        end_label(ax, d.dimension.iloc[-1], d["mean"].iloc[-1], label)
        for x, y in zip(d.dimension, d["mean"]):
            ax.annotate(f"{y:.3f}", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.5)
    dims = sorted(df.dimension.unique())
    ax.set(xscale="log", ylim=(0, 0.85), xlabel="Embedding dimension",
           ylabel=f"Mean over {int(df.queries.iloc[0])} queries (95% CI shaded)",
           title="Retrieval quality by dimension (FiQA subset, plaintext)")
    ax.set_xticks(dims, dims)
    ax.minorticks_off()
    save(fig, "fig5_dimension_quality")


def fig6_tradeoff():
    quality = summary("retrieval_quality")
    quality = quality[quality.metric == "ndcg_at_10"].set_index("dimension")["mean"]
    df = summary("dimension_tradeoff")
    df["ndcg"] = df.original_dimension.map(quality)
    points = df[["server_eval_ms_median", "ndcg"]].to_numpy()
    df["pareto"] = [not any((q[0] <= p[0] and q[1] >= p[1]) and (q[0] < p[0] or q[1] > p[1]) for q in points)
                    for p in points]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for method in ("packed", "diagonal"):
        d = df[df.method == method].sort_values("original_dimension")
        ax.plot(d.server_eval_ms_median, d.ndcg, color=COLORS[method], lw=1.2, alpha=0.5)
        for r in d.itertuples():
            ax.plot(r.server_eval_ms_median, r.ndcg, MARKERS[method], ms=9, color=COLORS[method],
                    mfc=COLORS[method] if r.pareto else "white", mew=1.8)
            ax.annotate(f"{r.original_dimension}", (r.server_eval_ms_median, r.ndcg), xytext=(0, -15),
                        textcoords="offset points", ha="center", fontsize=8.5)
    ax.plot([], [], "D", color=COLORS["diagonal"], label="Diagonal")
    ax.plot([], [], "o", color=COLORS["packed"], label="Packed")
    ax.plot([], [], "o", color=MUTED, mfc=MUTED, label="Filled: Pareto-efficient")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.margins(x=0.1, y=0.18)
    ax.set(xscale="log", xlabel="Server time per query (ms)", ylabel="nDCG@10",
           title="Quality against latency (labels: embedding dimension)")
    save(fig, "fig6_tradeoff")
    df[["method", "original_dimension", "server_eval_ms_median", "ndcg", "pareto"]].to_csv(
        BASE / "summaries" / "pareto.csv", index=False)


def fig7_breakdown():
    dim = cfg["scalability"]["dimension"]
    df = summary("packing_efficiency")
    df = df[df.original_dimension == dim].set_index("method")
    parts = [("rotate_ms", "Rotation", "#257de0"), ("rescale_ms", "Rescale", "#f47230"),
             ("multiply_ms", "Multiplication", "#00b894"), ("add_ms", "Addition", "#f2a600"),
             ("encryption_ms_median", "Encryption", "#ee7fac"), ("decryption_ms_median", "Decryption", "#6a4ce2")]
    methods = ["diagonal", "packed", "naive"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    left = np.zeros(len(methods))
    totals = np.array([sum(df.loc[m, c] for c, _, _ in parts) for m in methods])
    for column, label, color in parts:
        share = np.array([df.loc[m, column] for m in methods]) / totals * 100
        ax.barh(methods, share, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.58, label=label)
        for i, s in enumerate(share):
            if s >= 6:
                ax.text(left[i] + s / 2, i, f"{s:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color in ("#257de0", "#6a4ce2") else INK)
        left += share
    ax.set_yticks(range(len(methods)), [f"{m.capitalize()}\n{t:,.0f} ms" for m, t in zip(methods, totals)], color=INK)
    ax.set(xlim=(0, 100), xlabel="Share of online query time (%)",
           title=f"Where the time goes ({cfg['packing']['documents']:,} documents, d = {dim})")
    ax.grid(False)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=8.5, handlelength=1, columnspacing=1)
    raw = pd.read_csv(BASE / "raw" / "packing_efficiency.csv")
    keygen = raw[raw.original_dimension == dim].groupby("method").keygen_ms.median()
    ops = summary("operation_profiling").set_index("operation")["median"]
    ax.text(0, -0.36, f"One-time costs, not in the bars: key generation {keygen['diagonal']:.0f} ms (diagonal) or "
            f"{keygen['packed']:.0f} ms (packed, naive);\nencoding documents, "
            f"{ops['plaintext encoding'] / 1000:.2f} ms per plaintext.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    save(fig, "fig7_breakdown")


def fig8_error():
    errors = np.load(BASE / "raw" / "correctness_errors.npz")
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bins = np.linspace(-11, -3.5, 90)
    for method in ("naive", "packed", "diagonal"):
        magnitude = np.log10(np.maximum(np.abs(errors[method]), 1e-12))
        ax.hist(magnitude, bins=bins, histtype="step", lw=1.8, color=COLORS[method], label=method.capitalize())
    ax.axvline(-4, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(-4.06, ax.get_ylim()[1] * 0.96, "test tolerance", ha="right", va="top", fontsize=8.5, color=MUTED)
    ticks = range(-11, -3)
    ax.set_xticks(list(ticks), [f"$10^{{{t}}}$" for t in ticks])
    ax.set(xlabel="Absolute error of a decrypted score", ylabel="Scores",
           title=f"CKKS error against plaintext ({sum(len(errors[m]) for m in errors):,} scores)")
    ax.legend(loc="upper left")
    save(fig, "fig8_error")


def fig9_communication():
    dim = cfg["scalability"]["dimension"]
    df = summary("packing_efficiency")
    df = df[df.original_dimension == dim].set_index("method")
    kinds = [("query_ciphertext_bytes", "Query upload"), ("result_ciphertext_bytes", "Result download"),
             ("evaluation_key_bytes", "Rotation keys\n(once per session)")]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    for i, method in enumerate(["naive", "packed", "diagonal"]):
        values = np.array([df.loc[method, c] for c, _ in kinds]) / 1000
        x = np.arange(3) + (i - 1) * 0.27
        ax.bar(x, values, 0.24, color=COLORS[method], label=method.capitalize())
        for xi, v in zip(x, values):
            ax.text(xi, v * 1.12, f"{v / 1000:.1f} MB" if v >= 1000 else f"{v:.0f} KB", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(10, 3_000_000)
    ax.set_xticks(range(3), [label for _, label in kinds], color=INK)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Serialized size (KB, log scale)",
           title=f"Bytes sent per query ({cfg['packing']['documents']:,} documents, d = {dim})")
    ax.legend(loc="upper left", ncol=3)
    save(fig, "fig9_communication")


def main() -> None:
    for figure in (fig1_architecture, fig2_scalability, fig3_speedup, fig4_dimension_latency,
                   fig5_dimension_quality, fig6_tradeoff, fig7_breakdown, fig8_error, fig9_communication):
        try:
            figure()
        except FileNotFoundError as e:
            print(f"[figures] PENDING {figure.__name__}: missing {e.filename}")


if __name__ == "__main__":
    main()
