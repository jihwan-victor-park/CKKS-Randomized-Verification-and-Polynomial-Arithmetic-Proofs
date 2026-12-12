"""Figures A-G for the integrity extension, drawn only from results/verification/raw/.

A figure whose data file is missing is skipped with a message, never drawn from guesses.
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import ROOT  # noqa: E402

RAW = ROOT / "results" / "verification" / "raw"
OUT = ROOT / "results" / "verification" / "figures"
COLORS = {"naive": "#f47230", "packed": "#257de0", "diagonal": "#00b894"}
K_COLORS = {1: "#9ecae1", 2: "#6baed6", 4: "#2171b5", 8: "#08306b"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "figure.dpi": 110,
    "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"[figures] {name}")


def need(*files):
    missing = [f for f in files if not (RAW / f).exists()]
    if missing:
        print(f"[figures] skipped: missing {missing}")
    return not missing


def figA_architecture():
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.set(xlim=(0, 100), ylim=(0, 62))
    ax.axis("off")

    def zone(x, y, w, h, title, sub, fill, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", weight="bold", fontsize=10.5)
        ax.text(x + w / 2, y + h - 6.2, sub, ha="center", fontsize=8, color=MUTED)

    def box(x, y, w, h, text, edge="#bbbbbb"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=edge, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.1, linespacing=1.25)

    def arrow(x0, y0, x1, y1, text=None, color=INK, dy=1.3, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color,
                                     lw=1.2, linestyle=ls))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", fontsize=7.8, color=color)

    zone(1, 44, 98, 17, "Trusted offline preprocessing", "run once, where the true database is available",
         "#f4f4f4", "#bbbbbb")
    box(4, 45.5, 29, 8, "Canonical records -> Merkle tree\nmanifest digest PINNED by client")
    box(36, 45.5, 29, 8, "Secret challenges: seed -> r (SHAKE-256)\nw = r^T D  (needs true D)")
    box(68, 45.5, 28, 8, "Tolerance: calibrated CKKS error\n(calibration queries only)")

    zone(1, 0, 43, 41, "Client (holds every secret)", "secret key, challenges, pinned digest", "#eaf3fc", "#257de0")
    box(3.5, 26.5, 38, 6, "1  embed + normalize q;  Enc(q) with CKKS")
    box(3.5, 18.5, 38, 6, "2  structure check, decrypt, extract M scores y")
    box(3.5, 10.5, 38, 6, "3  audit: |r^T y - w.q| <= tau for k fresh r", edge="#257de0")
    box(3.5, 2.5, 38, 6, "4  rank locally; verify records vs pinned root", edge="#257de0")

    zone(61, 0, 38, 41, "Server (untrusted)", "privacy: honest-but-curious; integrity: may cheat",
         "#fdf0e9", "#f47230")
    box(63.5, 21, 33, 9, "CKKS evaluation on public D\nnaive / packed / diagonal")
    box(63.5, 3, 33, 9, "Hosts records + Merkle proofs\n(learns WHICH indices are fetched)")

    arrow(41.5, 29.5, 63.5, 27.5, "Enc(q), request id", "#257de0")
    arrow(63.5, 23.5, 41.5, 21.5, "Enc(scores)", "#f47230", dy=-2.6)
    arrow(41.5, 6.8, 63.5, 9.5, "top-K indices", "#f47230", dy=2.0)
    arrow(63.5, 5, 41.5, 4.2, "records + proofs", MUTED, dy=-2.6)
    arrow(18.5, 45.5, 18.5, 41, None, MUTED, ls="--")
    arrow(50.5, 45.5, 38, 41, None, MUTED, ls="--")
    ax.text(46, 42.4, "secrets stay on the client", fontsize=7.8, color=MUTED, ha="left")
    ax.set_title("Figure A. Privacy (CKKS) plus integrity (Merkle commitment, private randomized audit)")
    save(fig, "figA_architecture")


def figB_merkle():
    if not need("merkle.csv"):
        return
    df = pd.read_csv(RAW / "merkle.csv")
    syn = df[df.dataset == "synthetic"].groupby("document_count").median(numeric_only=True)
    fiqa = df[df.dataset == "fiqa"].median(numeric_only=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    M = syn.index.values
    a.plot(M, syn.sibling_bytes_max, marker="o", color=COLORS["packed"], label="measured (largest proof)")
    grid = np.logspace(2, 4, 50)
    a.plot(grid, 32 * np.ceil(np.log2(grid)), ls="--", color=MUTED, lw=1.2, label="32 x ceil(log2 M)")
    a.scatter([5000], [fiqa.sibling_bytes_max], marker="*", s=130, color=COLORS["diagonal"], zorder=3,
              label="real FiQA (5,000)")
    for m, v in zip(M, syn.sibling_bytes_max):
        a.annotate(f"{int(v)} B", (m, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    a.set(xscale="log", xlabel="documents M", ylabel="sibling hash bytes per proof", ylim=(0, 520),
          title="Proof size grows with log M")
    a.legend(loc="lower right", fontsize=8)
    b.plot(M, syn.proof_verify_us_median, marker="o", color=COLORS["packed"], label="Merkle path only")
    b.plot(M, syn.record_verify_us_median, marker="s", color=COLORS["naive"],
           label="whole record (hash ~0.8 KB text + path)")
    b.set(xscale="log", xlabel="documents M", ylabel="median verification time (us)", ylim=(0, None),
          title="Verification takes microseconds")
    b.legend(loc="center right", fontsize=8)
    fig.text(0.01, -0.04, "Synthetic records with FiQA-like text lengths; SHA-256; one thread, Apple M6. "
             f"Building the tree for 10,000 records: {syn.total_commit_ms.loc[10000]:.0f} ms.",
             fontsize=8, color=MUTED)
    fig.suptitle("Figure B. Merkle membership proofs", x=0.01, ha="left", weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figB_merkle")


def figC_complexity():
    if not need("audit_cost.csv"):
        return
    df = pd.read_csv(RAW / "audit_cost.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.7))
    M = np.array(sorted(df.document_count.unique()))
    d = 256
    a.plot(M, M * d, marker="o", color=MUTED, label="recompute D q:  M d multiplications")
    a.plot(M, 4 * (M + d), marker="o", color=COLORS["packed"], label="audit, k = 4:  4 (M + d)")
    a.set(xscale="log", yscale="log", xlabel="documents M", ylabel="multiply-adds (count, not time)",
          title="Theory (d = 256)")
    a.legend(fontsize=8, loc="upper left")
    sub = df[(df.dimension == d) & (df.challenges == 4)].set_index("document_count")
    b.plot(M, sub.full_recompute_us, marker="o", color=MUTED, label="recompute D q (NumPy, 1 thread)")
    b.plot(M, sub.online_seeded_us, marker="s", color=COLORS["naive"], label="audit, seed stored (regenerate r)")
    b.plot(M, sub.online_stored_us, marker="D", color=COLORS["packed"], label="audit, r stored")
    big = df[(df.dimension == 768) & (df.challenges == 4)].set_index("document_count")
    b.plot(M, big.full_recompute_us, ls="--", lw=1.2, color=MUTED, label="recompute, d = 768")
    b.set(xscale="log", yscale="log", xlabel="documents M", ylabel="median time (us)",
          title="Measured (d = 256, k = 4)")
    b.legend(fontsize=7.6, loc="upper left")
    big_m = df[(df.document_count >= 5000) & (df.challenges == 4)]
    ratio = big_m.full_recompute_us / big_m.online_stored_us
    seeded_wins = df[(df.challenges == 4) & (df.online_seeded_us < df.full_recompute_us)]
    wins = ", ".join(f"M = {r.document_count:,}, d = {r.dimension}" for r in seeded_wins.itertuples()) or "nowhere"
    fig.text(0.01, -0.06, f"Regenerating r with SHAKE-256 dominates the seeded audit: it beats recomputation only at "
             f"{wins}. Keeping r in memory (8M bytes per challenge) makes the audit {ratio.min():.0f}-{ratio.max():.0f}x "
             "faster than recomputation for M >= 5,000 (all d). All measured, one thread.",
             fontsize=8, color=MUTED, wrap=True)
    fig.suptitle("Figure C. Online verification cost: theory versus measurement", x=0.01, ha="left",
                 weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figC_complexity")


def figD_detection():
    if not need("tampering_score_level.csv"):
        return
    df = pd.read_csv(RAW / "tampering_score_level.csv")
    df = df[df.attack == "A single score"]
    configs = [("diagonal-d256-M5000", "Diagonal, d = 256, M = 5,000"),
               ("packed-d256-M5000", "Packed, d = 256, M = 5,000"),
               ("naive-d256-M1000", "Naive, d = 256, M = 1,000")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (cfg, title) in zip(axes, configs):
        sub = df[df.config == cfg]
        tau = sub.tau.iloc[0]
        grid = np.logspace(-5.3, -0.7, 200)
        for k in (1, 2, 4, 8):
            s = sub[sub.k == k].assign(mag=lambda x: x.variant.astype(float)).sort_values("mag")
            ax.plot(s.mag, s.detection_rate, marker="o", color=K_COLORS[k], label=f"k = {k}")
            ax.fill_between(s.mag, s.ci_low, s.ci_high, color=K_COLORS[k], alpha=0.15, lw=0)
        ax.plot(grid, 1 - np.minimum(1, tau / grid), ls=":", color=INK, lw=1.2, label="bound, k = 1")
        ax.axvline(tau, color=MUTED, lw=1, ls="--")
        ax.text(tau * 1.15, 0.04, f"tau = {tau:.1e}", fontsize=8, color=MUTED)
        ax.set(xscale="log", xlabel="size of the corruption (one score)", title=title, ylim=(-0.03, 1.05))
    axes[0].set_ylabel("detection rate")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.text(0.01, -0.05, "Score-level simulation on real decrypted CKKS outputs of held-out queries; 400 trials "
             "per point, fresh secret challenges each; bands are 95% Wilson intervals. Dotted: the "
             "guarantee Pr[detect] >= 1 - tau/a for one challenge.", fontsize=8, color=MUTED)
    fig.suptitle("Figure D. Detection probability against corruption size", x=0.01, ha="left",
                 weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figD_detection")


def figE_tolerance():
    if not need("tolerance_sweep.csv", "tolerance_policies.csv"):
        return
    sweep = pd.read_csv(RAW / "tolerance_sweep.csv")
    pol = pd.read_csv(RAW / "tolerance_policies.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, cfg, title in ((axes[0], "packed-d256-M5000", "Packed"), (axes[1], "diagonal-d256-M5000", "Diagonal")):
        s = sweep[sweep.config == cfg]
        ax.plot(s.tau, s.false_rejection_rate, color=COLORS["naive"], marker="o", ms=3.5,
                label="honest answers rejected")
        for a, c in (("0.0001", "#c6dbef"), ("0.001", "#6baed6"), ("0.01", "#08306b")):
            ax.plot(s.tau, s[f"false_acceptance_single_{a}"], color=c, label=f"corrupted by {float(a):g}: accepted")
        p = pol[pol.config == cfg].set_index("policy")
        for name, lbl in (("hoeffding (default)", "default"), ("cauchy-schwarz", "C-S"), ("l1 / worst case", "l1")):
            x = p.loc[name, "median_tau"]
            ax.axvline(x, color=MUTED, lw=1, ls="--")
            ax.text(x * 1.08, 0.93, lbl, fontsize=8, color=MUTED, rotation=90, va="top")
        ax.set(xscale="log", xlabel="tolerance tau", title=f"{title}, d = 256, M = 5,000", ylim=(-0.03, 1.03))
    axes[0].set_ylabel("rate (one challenge)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.12, "Honest: real CKKS outputs of held-out queries, 200 fresh challenges each. Corrupted: "
             "the same checks with one score shifted (score-level simulation). Dashed: default "
             "(Hoeffding), Cauchy-Schwarz and l1 thresholds.", fontsize=8, color=MUTED)
    fig.suptitle("Figure E. The tolerance trade-off", x=0.01, ha="left", weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figE_tolerance")


def figF_overhead():
    if not need("verification_overhead.csv", "verification_one_time.json"):
        return
    df = pd.read_csv(RAW / "verification_overhead.csv")
    one = json.loads((RAW / "verification_one_time.json").read_text())
    order = ["original", "+merkle", "+audit", "+both"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, method in zip(axes[:2], ("diagonal", "packed")):
        s = df[df.method == method].groupby("variant").total_ms
        med, lo, hi = s.median()[order], s.quantile(0.25)[order], s.quantile(0.75)[order]
        x = np.arange(4)
        ax.bar(x, med, color=[GRID, "#c6dbef", "#6baed6", COLORS[method]], width=0.62,
               yerr=[med - lo, hi - med], capsize=3, ecolor=MUTED)
        for i, (v, top) in enumerate(zip(med, hi)):
            ax.text(i, top + med.max() * 0.015, f"{v:.0f}" if v > 200 else f"{v:.1f}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_xticks(x, ["original", "+Merkle", "+audit", "+both"])
        ax.set(ylabel="total query latency (ms)", title=f"{method.capitalize()} (median, IQR)",
               ylim=(0, med.max() * 1.2))
    comp = df.groupby("method")[["audit_ms", "records_fetch_ms", "records_verify_ms"]].median()
    audit = df[df.variant.isin(["+audit", "+both"])].groupby("method").audit_ms.median()
    rec = df[df.variant.isin(["+merkle", "+both"])].groupby("method")[["records_fetch_ms", "records_verify_ms"]].median()
    labels = ["audit (k = 4)", "fetch 10 records", "verify 10 proofs"]
    vals = [[audit[m], rec.loc[m, "records_fetch_ms"], rec.loc[m, "records_verify_ms"]] for m in ("diagonal", "packed")]
    y = np.arange(3)
    for j, (m, v) in enumerate(zip(("diagonal", "packed"), vals)):
        axes[2].barh(y + (j - 0.5) * 0.36, v, height=0.34, color=COLORS[m], label=m)
        for yi, vi in zip(y, v):
            axes[2].text(vi + 0.01, yi + (j - 0.5) * 0.36, f"{vi:.2f} ms", va="center", fontsize=8)
    axes[2].set_yticks(y, labels)
    axes[2].invert_yaxis()
    axes[2].set(xlabel="added time per query (ms, median)", title="What integrity adds online", xlim=(0, 1.0))
    axes[2].legend(fontsize=8, loc="lower right")
    del comp
    fig.text(0.01, -0.07, f"FiQA, 5,000 documents, d = 256, 16 queries per variant, real server process. "
             f"One-time, not in these bars: committing the database {one['commit_ms']:.0f} ms; "
             f"challenges {one['pool_ms_per_challenge']:.2f} ms each ({one['client_state_bytes_per_challenge']} bytes of "
             "client state each). The end-to-end differences in the left panels are within run-to-run noise.",
             fontsize=8, color=MUTED, wrap=True)
    fig.suptitle("Figure F. End-to-end cost of adding integrity", x=0.01, ha="left", weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figF_overhead")


def figG_snark():
    path = ROOT / "experiments" / "polynomial_proof" / "results" / "snark_bench.csv"
    if not path.exists():
        print("[figures] skipped figG: SNARK experiment has no results")
        return
    df = pd.read_csv(path)
    if not df.all_verified.all():
        raise SystemExit("snark_bench.csv contains a configuration whose proofs did not verify")
    series = [("polymul", 17, "c = a*b, Q = 2^16+1", COLORS["diagonal"], "o", "-"),
              ("polymul", 32, "c = a*b, 32-bit Q", COLORS["packed"], "o", "-"),
              ("ctptmul", 32, "(c0 p, c1 p), p private + MiMC commitment", COLORS["naive"], "s", "-")]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.8))
    for circuit, qb, label, color, marker, ls in series:
        s = df[(df.circuit == circuit) & (df.q_bits == qb)].sort_values("n")
        a.plot(s.n, s.constraints, marker=marker, color=color, label=label)
        b.plot(s.n, s.prove_ms, marker=marker, color=color, label=f"prove: {label}")
        c.plot(s.n, s.setup_ms / 1000, marker=marker, color=color, label=label)
    s = df[(df.circuit == "polymul") & (df.q_bits == 32)].sort_values("n")
    b.plot(s.n, s.verify_ms, marker="o", ls="--", color=MUTED, label="verify (all circuits: 0.6-1.0 ms)")
    n = np.array(sorted(df.n.unique()))
    a.plot(n, n.astype(float) ** 2, ls=":", color=MUTED, label="N^2 (one constraint per a_i b_j)")
    for ax in (a, b, c):
        ax.set(xscale="log", yscale="log", xlabel="ring dimension N")
        ax.set_xticks(n, [str(v) for v in n])
        ax.minorticks_off()
    a.set(ylabel="R1CS constraints", title="Circuit size")
    b.set(ylabel="median time per proof (ms)", title="Prove and verify")
    c.set(ylabel="seconds", title="One-time Groth16 setup")
    a.set_ylim(top=a.get_ylim()[1] * 60)  # headroom so the legends sit above the data
    b.set_ylim(top=b.get_ylim()[1] * 40)
    a.legend(fontsize=7.4, loc="upper left")
    b.legend(fontsize=7.4, loc="upper left")
    big = df[(df.circuit == "polymul") & (df.q_bits == 32)].sort_values("n").iloc[-1]
    c.annotate(f"N = {int(big.n)}, 32-bit Q:\nsetup {big.setup_ms / 1000:.1f} s\nproving key {big.pk_bytes / 1e6:.0f} MB\n"
               f"peak memory {big.peak_rss_mb:,.0f} MB", (0.04, 0.96), xycoords="axes fraction",
               fontsize=7.6, color=INK, va="top", ha="left")
    fig.text(0.01, -0.06, "gnark v0.16.5, Groth16 on BN254, Apple M6; 5 proofs per point, all verified; proof = "
             f"{int(df.proof_bytes.iloc[0])} bytes everywhere. Single-party development setup (insecure). "
             "Toy single-prime Q: one ring multiplication, not a CKKS evaluation\n(SEAL uses N = 8192 and a "
             "multi-prime modulus). Verification grows slightly because the 3N coefficients are public inputs.",
             fontsize=8, color=MUTED)
    fig.suptitle("Figure G. Proving one negacyclic polynomial multiplication with a SNARK", x=0.01, ha="left",
                 weight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "figG_snark")


if __name__ == "__main__":
    for f in (figA_architecture, figB_merkle, figC_complexity, figD_detection, figE_tolerance, figF_overhead,
              figG_snark):
        f()
