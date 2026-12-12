"""Figures 1-10 for the v3 paper, from saved results only (vector PDF + PNG).

Colours: A conventional = neutral grey (baseline), B local = blue, C CKKS = orange,
D CKKS+PIR = aqua (validated with the dataviz palette checker; grey is the deliberate neutral
baseline). Every series also has its own marker and a direct label, so colour is never the only
cue. Modelled or analytic content is labelled on the figure itself.

    python benchmarks/v3_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from common import ROOT  # noqa: E402
from v3_common import FIGURES, RAW  # noqa: E402

PAPER_FIG = ROOT / "paper" / "figures"
COL = {"A_conventional": "#666666", "B_local": "#257de0", "C_ckks": "#f47230", "D_ckks_pir": "#00b894"}
MARK = {"A_conventional": "s", "B_local": "o", "C_ckks": "^", "D_ckks_pir": "D"}
NAME = {"A_conventional": "A conventional", "B_local": "B local", "C_ckks": "C CKKS",
        "D_ckks_pir": "D CKKS+PIR"}
METHOD_COL = {"naive": "#257de0", "packed": "#f47230", "diagonal": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
                     "axes.labelsize": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
                     "lines.markersize": 5.5, "pdf.fonttype": 42, "savefig.dpi": 200})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    for d in (FIGURES, PAPER_FIG):
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#f4f6fa", ec=INK2, size=7.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            weight=weight, wrap=True)


def arrow(ax, x0, y0, x1, y1, text="", color=INK2, dy=0.03, tx=None, ty=None):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1))
    if text:
        x = (x0 + x1) / 2 if tx is None else tx
        y = (y0 + y1) / 2 + dy if ty is None else ty
        ax.text(x, y, text, ha="center", va="bottom" if dy >= 0 else "top", fontsize=6.3, color=color,
                linespacing=1.1)


# ---- Figure 1: conventional vs hybrid (schematic) ----------------------------------------
def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [0.85, 1.15], "wspace": 0.08})
    for ax in (a, b):
        ax.set_xlim(-0.03, 1.04), ax.set_ylim(0, 1), ax.axis("off")
    a.set_title("(a) Conventional cloud retrieval", loc="left")
    box(a, 0.0, 0.36, 0.3, 0.28, "Device\ntask text,\npersonal\ndata", size=7)
    box(a, 0.56, 0.58, 0.44, 0.3, "Retrieval provider\nsees text, embedding,\nscores, results", fc="#eeeeee", size=6.8)
    box(a, 0.56, 0.1, 0.44, 0.3, "Cloud LLM\nsees instruction\n+ context", fc="#eeeeee", size=6.8)
    arrow(a, 0.3, 0.58, 0.56, 0.73, "plaintext\nquery", COL["A_conventional"], tx=0.38, ty=0.72)
    arrow(a, 0.3, 0.42, 0.56, 0.25, "instruction\n+ context", INK2, dy=-0.05, tx=0.38, ty=0.3)
    b.set_title("(b) Privacy-aware hybrid (this work)", loc="left")
    box(b, 0.0, 0.16, 0.36, 0.72, "", fc="#f4f8fe", ec=COL["B_local"])
    b.text(0.18, 0.82, "Trusted device", ha="center", va="center", fontsize=7.5, weight="bold", color=INK)
    box(b, 0.02, 0.6, 0.32, 0.15, "local router\n(rules, no model)", size=6.5)
    box(b, 0.02, 0.41, 0.32, 0.15, "B: local search\n+ SQLite", size=6.5, ec=COL["B_local"])
    box(b, 0.02, 0.22, 0.32, 0.15, "keys, audit state,\npinned manifest", size=6.5)
    box(b, 0.6, 0.5, 0.4, 0.4, "Retrieval provider\nC: sees Enc(q),\nthen fetched ids\nD: Enc(q) + PIR query\nA: public tasks only",
        fc="#fff6f0", ec=COL["C_ckks"], size=6.5)
    box(b, 0.6, 0.04, 0.4, 0.3, "Cloud LLM (optional)\nstill sees what\nit is sent", fc="#eeeeee", size=6.5)
    arrow(b, 0.36, 0.72, 0.6, 0.8, "Enc(q)", COL["C_ckks"], tx=0.47, ty=0.8)
    arrow(b, 0.6, 0.6, 0.36, 0.5, "Enc(scores),\nrecords\n+ Merkle proofs", COL["D_ckks_pir"], dy=-0.03,
          tx=0.48, ty=0.5)
    arrow(b, 0.36, 0.25, 0.6, 0.19, "not in this\nprototype", INK2, tx=0.48, ty=0.24)
    save(fig, "fig01_architecture")


# ---- Figure 2 + exposure table -----------------------------------------------------------
EXPOSURE_COLS = ["Instruction", "Query emb.", "Doc. text", "Doc. emb.", "Fetched ids", "Scores",
                 "Retrieved ctx.", "Identity", "Timing"]
# 2 = observes, 1 = partially / conditionally, 0 = does not. Retrieval provider rows follow the
# construction and were checked against the emulator's logs; LLM rows assume the user sends it
# the instruction and retrieved context (the common case), which no retrieval scheme can hide.
EXPOSURE = {
    ("A", "Retrieval provider"): [2, 2, 2, 2, 2, 2, 2, 2, 2],
    ("B", "Retrieval provider"): [0, 0, 1, 1, 0, 0, 0, 1, 1],
    ("C", "Retrieval provider"): [0, 0, 2, 2, 2, 0, 1, 2, 2],
    ("D", "Retrieval provider"): [0, 0, 2, 2, 0, 0, 0, 2, 2],
    ("any", "Cloud LLM (if used)"): [2, 0, 1, 0, 0, 0, 2, 2, 2],
    ("any", "Network observer"): [0, 0, 0, 0, 0, 0, 0, 2, 2],
}
EXPOSURE_NOTE = {("B", "Doc. text"): "corpus only, if downloaded", ("C", "Retrieved ctx."): "via fetched ids"}


def fig2_and_table():
    rows = list(EXPOSURE)
    mat = np.array([EXPOSURE[r] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    cmap = matplotlib.colors.ListedColormap(["#ffffff", "#f9c9a8", "#e0662b"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(EXPOSURE_COLS)), EXPOSURE_COLS, rotation=25, ha="right")
    ax.set_yticks(range(len(rows)), [f"{a} · {p}" if a != "any" else p for a, p in rows])
    ax.grid(False)
    for i in range(len(rows)):
        for j in range(len(EXPOSURE_COLS)):
            ax.text(j, i, ["no", "partial", "yes"][mat[i, j]], ha="center", va="center", fontsize=6.5,
                    color=INK if mat[i, j] < 2 else "white")
    ax.set_xticks(np.arange(-.5, len(EXPOSURE_COLS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    ax.set_title("What each remote party can observe (by construction; provider rows checked against logs)",
                 loc="left", fontsize=8.5)
    save(fig, "fig02_exposure")
    lines = [r"\begin{table*}[t]\centering\small", r"\caption{What each remote party can observe per query. "
             r"\emph{yes}: observed; \emph{part.}: partially or conditionally (B: the provider sees only a "
             r"one-time bulk download of a public corpus; C: retrieved context is identifiable from the "
             r"fetched ids); \emph{no}: not observed. Rows for the retrieval provider follow the construction "
             r"and were checked against the emulator's logs. The LLM row assumes the user sends it the "
             r"instruction and retrieved context.}\label{tab:exposure}",
             r"\setlength{\tabcolsep}{3pt}\begin{tabular}{l" + "c" * len(EXPOSURE_COLS) + "}", r"\toprule",
             "Party & " + " & ".join(EXPOSURE_COLS) + r" \\", r"\midrule"]
    for r in rows:
        label = f"{r[0]}: {r[1]}" if r[0] != "any" else r[1]
        lines.append(label + " & " + " & ".join(["no", "part.", "yes"][v] for v in EXPOSURE[r]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "exposure.tex").write_text("\n".join(lines) + "\n")


# ---- Figure 3: naive / packed / diagonal (v1 data) ----------------------------------------
def fig3():
    s = pd.read_csv(ROOT / "results" / "summaries" / "scalability.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m in ("naive", "packed", "diagonal"):
        d = s[s.method == m].sort_values("document_count")
        ax.errorbar(d.document_count, d.server_eval_ms_median,
                    yerr=[d.server_eval_ms_median - d.server_eval_ms_p25, d.server_eval_ms_p75 - d.server_eval_ms_median],
                    marker={"naive": "s", "packed": "o", "diagonal": "^"}[m], color=METHOD_COL[m], capsize=2, lw=1.6)
        last = d.iloc[-1]
        ax.annotate(m, (last.document_count, last.server_eval_ms_median), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("documents M"), ax.set_ylabel("server evaluation (ms), median, IQR")
    ax.set_title("Encrypted scoring cost, d = 256 (FiQA, v1 data)", loc="left")
    ax.set_xlim(right=ax.get_xlim()[1] * 3)
    save(fig, "fig03_methods")


# ---- Figure 4: dimension vs quality and cost ---------------------------------------------
def fig4():
    q = pd.read_csv(RAW / "quality_by_dimension.csv")
    q = q[q.family == "ALL"]
    v1 = pd.read_csv(ROOT / "results" / "summaries" / "dimension_tradeoff.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    series = [("email", 10000, "synthetic email, M=10,000", "#257de0", "o"),
              ("memory", 2000, "synthetic memory, M=2,000", "#f47230", "^"),
              ("fiqa", 5000, "FiQA, M=5,000", "#00b894", "s")]
    for corpus, size, label, c, mk in series:
        d = q[(q.corpus == corpus) & (q["size"] == size)].sort_values("dimension")
        a.fill_between(d.dimension, d.ndcg10_ci_low, d.ndcg10_ci_high, color=c, alpha=0.15, lw=0)
        a.plot(d.dimension, d.ndcg10, marker=mk, color=c, label=label)
    a.legend(fontsize=6.5, loc="lower right")
    a.set_xscale("log", base=2), a.set_xticks([64, 128, 256, 512, 768], ["64", "128", "256", "512", "768"])
    a.set_xlabel("embedding dimension d"), a.set_ylabel("nDCG@10 (95% bootstrap CI)")
    a.set_title("(a) Retrieval quality (plaintext = encrypted)", loc="left")
    for m in ("packed", "diagonal"):
        d = v1[v1.method == m].sort_values("original_dimension")
        b.errorbar(d.original_dimension, d.server_eval_ms_median,
                   yerr=[d.server_eval_ms_median - d.server_eval_ms_p25, d.server_eval_ms_p75 - d.server_eval_ms_median],
                   marker="o" if m == "packed" else "^", color=METHOD_COL[m], capsize=2)
        b.annotate(m, (d.original_dimension.iloc[-2], d.server_eval_ms_median.iloc[-2]), xytext=(-4, 7), ha="right",
                   textcoords="offset points", fontsize=7.5, color=INK)
    b.set_xscale("log", base=2), b.set_yscale("log")
    b.set_xticks([64, 128, 256, 512, 768], ["64", "128", "256", "512", "768"])
    b.set_xlabel("embedding dimension d"), b.set_ylabel("server evaluation (ms)")
    b.set_title("(b) CKKS cost, FiQA M=5,000 (v1 data)", loc="left")
    save(fig, "fig04_dimension")


# ---- Figure 5: architectures latency and bytes -------------------------------------------
def fig5():
    d = pd.read_csv(RAW / "architectures_combined.csv")
    d = d[d.dimension == 256]
    configs = [("email", 100), ("email", 1000), ("email", 10000), ("fiqa", 5000)]
    labels = ["email\n100", "email\n1,000", "email\n10,000", "FiQA\n5,000"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    width = 0.2
    for i, arch in enumerate(COL):
        meds, lo, hi, up, down = [], [], [], [], []
        for corpus, size in configs:
            x = d[(d.corpus == corpus) & (d["size"] == size) & (d.arch == arch)]
            meds.append(x.latency_ms.median()), lo.append(x.latency_ms.quantile(.25)), hi.append(x.latency_ms.quantile(.75))
            up.append(x.upload_bytes.median()), down.append(x.download_bytes.median())
        xs = np.arange(len(configs)) + (i - 1.5) * width
        meds, lo, hi = map(np.array, (meds, lo, hi))
        a.bar(xs, meds, width * 0.92, color=COL[arch], label=NAME[arch])
        a.errorbar(xs, meds, yerr=[meds - lo, hi - meds], fmt="none", ecolor=INK, lw=0.8, capsize=1.5)
        tot = np.array(up) + np.array(down)
        b.bar(xs, np.maximum(tot, 1), width * 0.92, color=COL[arch], label=NAME[arch])
    for ax in (a, b):
        ax.set_xticks(range(len(configs)), labels), ax.set_yscale("log"), ax.grid(axis="x", visible=False)
    a.set_ylabel("latency per query (ms), median, IQR"), b.set_ylabel("bytes per query (up + down)")
    a.set_title("(a) Latency, loopback, d = 256, top-5 fetched", loc="left")
    b.set_title("(b) Communication per query", loc="left")
    b.text(0.02, 0.97, "B sends nothing (plotted at 1 byte)", transform=b.transAxes, fontsize=6.5, color=INK2, va="top")
    a.legend(ncol=4, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.22))
    save(fig, "fig05_architectures")


# ---- Figure 6: PIR -----------------------------------------------------------------------
def fig6():
    p = pd.read_csv(RAW / "pir_scaling.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for layout, c, mk in (("large (FiQA, 12,288 B)", "#00b894", "D"), ("small (email, packed)", "#257de0", "o")):
        d = p[p.layout == layout].sort_values("records")
        a.errorbar(d.records, d.server_ms, yerr=[d.server_ms - d.server_ms_min, d.server_ms_max - d.server_ms],
                   marker=mk, color=c, capsize=2, label=layout)
    a.legend(fontsize=6.5, loc="upper left")
    a.set_xscale("log"), a.set_yscale("log"), a.set_xlabel("records M"), a.set_ylabel("server time per fetch (ms)")
    a.set_title("(a) PIR server time (median, min-max)", loc="left")
    d = p[p.layout.str.startswith("large")].sort_values("records")
    pir = d.upload_bytes + d.download_bytes
    b.plot(d.records, pir, marker="D", color="#00b894", label="PIR, per fetch")
    b.plot(d.records, 5 * pir, marker="D", color="#00b894", ls="--", label="PIR, 5 fetches (one query)")
    b.plot(d.records, d.full_download_bytes, marker="o", color="#257de0", label="download whole corpus (once)")
    b.plot(d.records, d.index_fetch_bytes_mean, marker="s", color="#666666", label="fetch by index (reveals id)")
    b.set_xscale("log"), b.set_yscale("log"), b.set_xlabel("records M"), b.set_ylabel("bytes")
    b.set_title("(b) Communication, large records", loc="left")
    b.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.42))
    save(fig, "fig06_pir")


# ---- Figure 7: modelled daily / monthly costs --------------------------------------------
def fig7():
    s = pd.read_csv(RAW / "daily_policies.csv")
    s = s[s.n == 100]
    policies = [("hybrid_S1", "hybrid (no replica)", "#f47230"), ("hybrid_S2_replica", "hybrid (local replica)", "#257de0"),
                ("all_conventional", "all conventional", "#666666"), ("all_encrypted", "all encrypted*", "#00b894")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    shares = sorted(s.share.unique())
    w = 0.2
    for i, (pol, label, c) in enumerate(policies):
        x = s[s.policy == pol].set_index("share").reindex(shares)
        xs = np.arange(len(shares)) + (i - 1.5) * w
        a.bar(xs, x.cost_usd_day * 30, w * 0.92, color=c, label=label)
        b.bar(xs, x.violations, w * 0.92, color=c)
    ticks = [f"{int(v * 100)}%\nsensitive" for v in shares]
    a.set_xticks(range(len(shares)), ticks)
    b.set_xticks(range(len(shares)), ticks)
    b.text(0.02, 0.97, "both hybrids, all local, all encrypted: 0", transform=b.transAxes, fontsize=6.5,
           color=INK2, va="top")
    a.set_yscale("log"), a.set_ylabel("modelled cost per month (USD)\n100 tasks/day, marginal")
    b.set_ylabel("tasks violating policy (of 100)")
    a.set_title("(a) MODELLED monthly operating cost", loc="left")
    b.set_title("(b) Privacy violations per day", loc="left")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    a.legend(fontsize=6.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.3))
    a.text(0.0, -0.33, "*personal semantic tasks priced with measured ct×ct search; structured tasks unsupported",
           transform=a.transAxes, fontsize=6, color=INK2)
    save(fig, "fig07_costs")


# ---- Figure 8: verification (v2 data) ----------------------------------------------------
def fig8():
    t = pd.read_csv(ROOT / "results" / "verification" / "raw" / "tampering_score_level.csv")
    t = t[t.attack == "A single score"].copy()
    t["a"] = t.variant.astype(float)
    o = pd.read_csv(ROOT / "results" / "verification" / "raw" / "verification_overhead.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for cfg, c, mk in (("diagonal-d256-M5000", "#00b894", "^"), ("packed-d256-M5000", "#f47230", "o")):
        for k, ls in ((1, ":"), (4, "-")):
            d = t[(t.config == cfg) & (t.k == k)].sort_values("a")
            a.plot(d.a, d.detection_rate, marker=mk, ls=ls, color=c, label=f"{cfg.split('-')[0]}, k={k}")
            a.fill_between(d.a, d.ci_low, d.ci_high, color=c, alpha=0.12, lw=0)
    a.set_xscale("log"), a.set_xlabel("corruption of one score (|e|∞)"), a.set_ylabel("detection rate (95% CI)")
    a.set_title("(a) Audit detection, score-level simulation (v2)", loc="left")
    a.legend(fontsize=6.5, loc="lower right")
    g = o.groupby(["method", "variant"]).total_ms.median().unstack()
    order = [v for v in ("original", "+merkle", "+audit", "+both") if v in g.columns]
    for m, mk in (("diagonal", "^"), ("packed", "o")):
        vals = g.loc[m, order]
        rel = 100 * (vals / vals["original"] - 1)
        b.plot(range(len(order)), rel, marker=mk, ls="none", ms=7, color=METHOD_COL[m],
               label=f"{m} (original {vals['original']:.0f} ms)")
    b.axhline(0, color=INK2, lw=0.8)
    b.text(0.98, 0.04, "negative values: run-to-run variation\n(the checks add work, never remove it)",
           transform=b.transAxes, ha="right", va="bottom", fontsize=6.3, color=INK2)
    b.set_xticks(range(len(order)), order), b.set_ylabel("change in end-to-end median (%)")
    b.set_title("(b) Overhead of Merkle + audit (v2)", loc="left"), b.legend(fontsize=6.5, loc="upper left")
    save(fig, "fig08_verification")


# ---- Figure 9: Groth16 (v2 data) ---------------------------------------------------------
def fig9():
    s = pd.read_csv(ROOT / "experiments" / "polynomial_proof" / "results" / "snark_bench.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for (circ, qb), c, mk in ((("polymul", 17), "#257de0", "o"), (("polymul", 32), "#f47230", "^"),
                              (("ctptmul", 32), "#00b894", "s")):
        d = s[(s.circuit == circ) & (s.q_bits == qb)].sort_values("n")
        if d.empty:
            continue
        lab = f"{circ}, {qb}-bit Q"
        a.plot(d.n, d.constraints, marker=mk, color=c, label=lab)
        b.plot(d.n, d.prove_ms, marker=mk, color=c, label=lab)
    xs = np.array([4, 1024])
    a.plot(xs, 1.25 * xs**2, color=INK2, ls=":", lw=1)
    a.text(30, 1.25 * 30**2 * 2.2, "∝ N² (reference)", fontsize=6.5, color=INK2)
    for ax in (a, b):
        ax.set_xscale("log", base=2), ax.set_yscale("log"), ax.set_xlabel("ring dimension N (toy)")
    a.set_ylabel("R1CS constraints"), b.set_ylabel("Groth16 prove time (ms)")
    a.set_title("(a) Circuit size (all proofs verified)", loc="left")
    b.set_title("(b) Proving time", loc="left"), a.legend(fontsize=6.5)
    save(fig, "fig09_snark")


# ---- Figure 10: privacy-constrained choice -----------------------------------------------
def fig10():
    dec = pd.read_csv(RAW / "daily_decisions.csv")
    dec = dec[dec.latency_ms.notna()]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    groups = [("research", "PUBLIC", "public research"), ("research", "CONFIDENTIAL", "confidential research"),
              ("email", "PRIVATE", "email"), ("memory", "PRIVATE", "memory"), ("scheduling", "PRIVATE", "scheduling"),
              ("finance", "PRIVATE", "finance")]
    for arch in COL:
        x = dec[dec.arch == arch]
        if x.empty:
            continue
        ax.scatter(x.latency_ms, x.measured_cost_usd.clip(lower=1e-12), s=14, marker=MARK[arch], color=COL[arch],
                   alpha=0.75, label=f"{NAME[arch]} (n={len(x)})", edgecolors="white", linewidths=0.3)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("measured latency per task (ms, loopback)"), ax.set_ylabel("cost per task (USD, modelled from measured use)")
    ax.set_title("Executed hybrid days: each point is one task, coloured by the architecture the router chose", loc="left")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig10_router")


def main():
    for f in (fig1, fig2_and_table, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10):
        try:
            f()
            print(f"[fig] {f.__name__} ok")
        except FileNotFoundError as e:
            print(f"[fig] {f.__name__} SKIPPED (pending data: {e.filename})")


if __name__ == "__main__":
    main()
