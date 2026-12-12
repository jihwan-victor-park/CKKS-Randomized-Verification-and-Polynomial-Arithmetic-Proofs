"""Generate paper/tables/numbers.tex (\\V... macros) and the results tables from raw outputs.

Every number in the paper's text and tables comes from this script, which reads only files under
results/ and data/workloads/. Nothing is typed in by hand, except the four network assumptions
marked ASSUMED below, and the PIR prime count, checked against the SEAL context.

    .venv/bin/python paper/make_numbers.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ciphersearch.agent.costs import Prices, Usage, cost, resident_memory_cost_per_month  # noqa: E402

V3 = ROOT / "results" / "v3" / "raw"
V2 = ROOT / "results" / "verification" / "raw"
V1 = ROOT / "results" / "summaries"
WL = ROOT / "data" / "workloads"
TABLES = ROOT / "paper" / "tables"

# ASSUMED network for the modelled wide-area latency (loopback was measured; this is not).
RTT_MS, UP_MBPS, DOWN_MBPS = 30.0, 20.0, 100.0
from ciphersearch.verification.tolerance import fp_error_bound  # noqa: E402

EPS_FP = fp_error_bound(5000, 256)  # float64 rounding bound (report/soundness_analysis.md)
ROUND_TRIPS = {"A_conventional": 1, "B_local": 0, "C_ckks": 2, "D_ckks_pir": 6}  # backends.py

macros: dict[str, str] = {}


def m(name: str, value) -> None:
    assert name.isalpha(), name
    macros[name] = str(value)


def ints(x) -> str:
    return f"{int(round(x)):,}".replace(",", "{,}")


def num(x, digits=2) -> str:
    return f"{x:.{digits}f}"


def sig(x, n=3) -> str:
    """n significant figures, no scientific notation for the ranges used here."""
    if x == 0:
        return "0"
    d = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    s = f"{x:,.{d}f}"
    return s.replace(",", "{,}")


def sci(x, digits=1) -> str:
    mant, exp = f"{x:.{digits}e}".split("e")
    return rf"\ensuremath{{{mant}\times 10^{{{int(exp)}}}}}"


def kb(b) -> str:
    return sig(b / 1e3)


def mb(b) -> str:
    return sig(b / 1e6)


def usd(x) -> str:
    return r"\$" + (sci(x) if x < 1e-3 else sig(x))


def pct(x, digits=0) -> str:
    return f"{100 * x:.{digits}f}" + r"\%"


def require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing input: {path.relative_to(ROOT)}")
    return path


# ---------------------------------------------------------------------------------------------
def workloads():
    email = json.loads(require(WL / "email.json").read_text())
    memory = json.loads(require(WL / "memory.json").read_text())
    cal = json.loads(require(WL / "calendar.json").read_text())
    fin = json.loads(require(WL / "finance.json").read_text())
    m("VEmailDocs", ints(len(email["doc_ids"])))
    m("VEmailQueries", ints(len(email["queries"])))
    m("VMemoryDocs", ints(len(memory["doc_ids"])))
    m("VMemoryQueries", ints(len(memory["queries"])))
    m("VEvents", ints(len(cal["events"] if isinstance(cal, dict) else cal)))
    m("VTransactions", ints(len(fin["transactions"])))
    fiqa_q = pd.read_csv(require(V3 / "quality_by_dimension.csv"))
    m("VFiqaQueries", ints(fiqa_q[(fiqa_q.corpus == "fiqa") & (fiqa_q.family == "ALL")].queries.iloc[0]))


def integrity_v2():
    mk = pd.read_csv(require(V2 / "merkle.csv"))
    mk = mk[(mk.dataset == "fiqa") & (mk.document_count == 5000)]
    m("VMerkleCommitMs", num(mk.total_commit_ms.median(), 1))
    m("VMerkleSiblings", int(mk.siblings_max.max()))
    m("VMerkleProofBytes", int(mk.sibling_bytes_max.max()))
    m("VMerkleVerifyUs", num(mk.proof_verify_us_median.median(), 1))
    h = pd.read_csv(require(V2 / "honest_audit.csv"))
    m("VHonestRejected", int(h.rejected.sum()))
    m("VHonestChecks", ints(h.checks.sum()))
    packed = h[h.config == "packed-d256-M5000"].iloc[0]
    # sigma_hat = 2 x calibration maximum, so the calibration maximum is sigma_hat / 2
    m("VViolFactor", num(packed.eval_max_rms / (packed.error_rms_model / 2), 1))
    m("VViolQueries", int(packed.queries_violating_error_model))
    m("VViolEvalQueries", int(packed.evaluation_queries))
    diag = h[h.config == "diagonal-d256-M5000"].iloc[0]
    tau = float(diag.tau)
    m("VTauDiag", sci(tau, 2))
    tp = pd.read_csv(require(V2 / "tolerance_policies.csv"))
    det = tp[(tp.config == "diagonal-d256-M5000") & tp.policy.str.startswith("hoeffding")]
    m("VDetDiagMilli", num(float(det["detection_single_0.001_k1"].iloc[0]), 3))
    bound_accept = (tau + EPS_FP) / 1e-3 + 2 ** -53
    m("VBoundDiagMilli", num(1 - bound_accept, 3))
    m("VEpsFp", sci(EPS_FP, 1))
    t = pd.read_csv(require(V2 / "tampering_score_level.csv"))
    entry = t[(t.variant == "minimal entry into top 10") & (t.k == 4)]
    m("VEntryDiag", pct(float(entry[entry.config == "diagonal-d256-M5000"].detection_rate.iloc[0]), 1))
    m("VEntryPacked", pct(float(entry[entry.config == "packed-d256-M5000"].detection_rate.iloc[0]), 0))
    o = pd.read_csv(require(V2 / "verification_overhead.csv"))
    m("VAuditMs", num(o[(o.method == "diagonal") & (o.variant == "+audit")].audit_ms.median(), 2))


def rerun_rule():
    o = pd.read_csv(require(V3 / "other_runs" / "architectures_full_run_1.csv"))
    g = o[o.corpus == "fiqa"].groupby(["arch", "dimension"]).latency_ms
    m("VOrigMaxOverMin", ints((g.max() / g.min()).max()))
    env = json.loads(require(V3 / "architectures.env.json").read_text())
    m("VOrigLoad", num(env["load_average"][1], 1))
    v1 = pd.read_csv(require(V1 / "scalability.csv"))
    v1 = v1[v1.document_count == 5000].set_index("method")
    m("VVoneMaxErrDiag", sci(v1.loc["diagonal", "max_error"], 1))
    m("VVoneMaxErrPacked", sci(v1.loc["packed", "max_error"], 1))
    j = json.loads(require(V3 / "architectures_combined.json").read_text())
    o, r = j["fiqa_original_iqr_over_median"].values(), j["fiqa_rerun_iqr_over_median"].values()
    m("VOrigIqrRange", f"{min(o):.2f}--{max(o):.2f}")
    m("VRerunIqrRange", f"{min(r):.2f}--{max(r):.2f}")
    assert j["used"] == "rerun"


# ---------------------------------------------------------------------------------------------
ARCH = ["A_conventional", "B_local", "C_ckks", "D_ckks_pir"]
LETTER = dict(zip(ARCH, "ABCD"))
CONFIGS = [("email", 100, "SmallEmail"), ("email", 1000, "MidEmail"), ("email", 10000, "BigEmail"),
           ("fiqa", 5000, "Fiqa")]


def architectures(prices: Prices):
    d = pd.read_csv(require(V3 / "architectures_combined.csv"))
    d = d[d.dimension == 256]
    ok = d[d.arch != "B_local"]
    m("VArchQueriesTotal", ints(len(d)))
    m("VAgreeMin", num(d.agreement_vs_local.min(), 2))
    m("VAllAccepted", "all" if bool(ok[ok.arch.isin(["C_ckks", "D_ckks_pir"])].accepted.all()) else "NOT all")
    m("VRecordsVerified", "all" if bool((ok.records_verified == ok.records_requested).all()) else "NOT all")
    rows = []
    for corpus, size, tag in CONFIGS:
        for arch in ARCH:
            x = d[(d.corpus == corpus) & (d["size"] == size) & (d.arch == arch)]
            lat = x.latency_ms
            u = Usage(x.server_cpu_ms.median(), x.client_cpu_ms.median(), x.upload_bytes.median(),
                      x.download_bytes.median())
            c = cost(u, prices)["total"]
            wan = (lat.median() + ROUND_TRIPS[arch] * RTT_MS
                   + 8 * u.upload_bytes / (UP_MBPS * 1e6) * 1e3 + 8 * u.download_bytes / (DOWN_MBPS * 1e6) * 1e3)
            L = LETTER[arch]
            m(f"VLat{tag}{L}", sig(lat.median()))
            m(f"VServer{tag}{L}", sig(x.server_cpu_ms.median()) if arch != "B_local" else "0")
            m(f"VClient{tag}{L}", sig(x.client_cpu_ms.median()))
            m(f"VUpKB{tag}{L}", kb(u.upload_bytes))
            m(f"VDownKB{tag}{L}", kb(u.download_bytes))
            m(f"VCost{tag}{L}", usd(c))
            m(f"VWan{tag}{L}", sig(wan))
            rows.append((corpus, size, arch, len(x), lat.median(), lat.quantile(.25), lat.quantile(.75),
                         x.server_cpu_ms.median(), x.client_cpu_ms.median(), u.upload_bytes, u.download_bytes,
                         c, wan))
    f = d[(d.corpus == "fiqa")]
    med = lambda a, col: f[f.arch == a][col].median()  # noqa: E731
    m("VRatioCAFiqa", num(med("C_ckks", "latency_ms") / med("A_conventional", "latency_ms"), 0))
    m("VRatioDCFiqa", num(med("D_ckks_pir", "latency_ms") / med("C_ckks", "latency_ms"), 0))
    m("VDPirShareFiqa", pct(med("D_ckks_pir", "d_pir_ms") / med("D_ckks_pir", "latency_ms"), 0))
    m("VDPirMsFiqa", sig(med("D_ckks_pir", "d_pir_ms")))
    m("VCEvalMsFiqa", sig(med("C_ckks", "d_server_eval_ms")))
    m("VWanRtt", int(RTT_MS)), m("VWanUp", int(UP_MBPS)), m("VWanDown", int(DOWN_MBPS))

    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{Per-query measurements at $d=256$, loopback, top 10 retrieved and 5 records fetched. "
             r"Latency is the median [IQR] over the sampled queries ($n$). CPU times and bytes are medians. "
             r"\emph{Cost} applies \cref{eq:cost} to the medians (modelled). \emph{WAN} adds an \emph{assumed} "
             rf"{int(RTT_MS)}\,ms RTT per round trip and a {int(UP_MBPS)}/{int(DOWN_MBPS)}\,Mbit/s up/down link to the "
             r"measured latency (modelled, not measured). FiQA rows are from the rerun (\cref{sec:method}).}"
             r"\label{tab:architectures}",
             r"\setlength{\tabcolsep}{4pt}\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r"Corpus & Arch. & $n$ & Latency (ms) & Provider CPU & Client CPU & Up & Down & Cost & WAN \\",
             r" & & & median [IQR] & (ms) & (ms) & (KB) & (KB) & (USD) & (ms) \\", r"\midrule"]
    last = None
    for corpus, size, arch, n, lm, l25, l75, sc, cc, up, down, c, wan in rows:
        label = (f"{'FiQA' if corpus == 'fiqa' else 'Email'} {size:,}".replace(",", "{,}")
                 if (corpus, size) != last else "")
        if last is not None and (corpus, size) != last:
            lines.append(r"\addlinespace")
        last = (corpus, size)
        lines.append(f"{label} & {LETTER[arch]} & {n} & {sig(lm)} [{sig(l25)}, {sig(l75)}] & "
                     f"{sig(sc) if arch != 'B_local' else '--'} & {sig(cc)} & "
                     f"{kb(up) if up else '0'} & {kb(down) if down else '0'} & {usd(c)} & {sig(wan)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TABLES / "architectures.tex").write_text("\n".join(lines) + "\n")

    one = {(x["corpus"], x["size"]): x for x in json.loads(require(V3 / "architectures_one_time.json").read_text())}
    for x in json.loads(require(V3 / "architectures_one_time_fiqa_rerun_abc.json").read_text()):
        one[(x["corpus"], x["size"])] = {**one.get((x["corpus"], x["size"]), {}), **x}
    fq = one[("fiqa", 5000)]
    m("VEvalKeyMB", mb(fq["ckks_eval_key_bytes"]))
    m("VBulkFiqaMB", mb(fq["bulk_download_bytes"]))
    m("VBulkFiqaMs", sig(fq["bulk_download_ms"]))
    m("VBulkVerifyFiqaMs", sig(fq["bulk_verify_ms"]))
    m("VBulkEmailMB", mb(one[("email", 10000)]["bulk_download_bytes"]))
    pir_d = json.loads(require(V3 / "architectures_one_time_fiqa_rerun_d.json").read_text())[0]
    m("VGaloisKeyMB", mb(pir_d["pir_galois_key_bytes"]))
    setup = pir_d["pir_layout"]["setup"]
    m("VPirStoredFiqaGB", sig(setup["stored_plaintext_bytes"] / 1e9))
    m("VPirPayloadFiqaMB", sig(setup["payload_bytes"] / 1e6))
    m("VPirExpansion", ints(setup["stored_plaintext_bytes"] / setup["payload_bytes"]))
    m("VPirPrecomputeFiqaS", sig(setup["precompute_s"]))
    primes, n_ring = 4, 8192  # BFVDefault(8192): 4 data-level primes (checked in pir/bfv.py context)
    per_plain = primes * n_ring * 8
    m("VPirPadFactor", num(setup["record_bytes"] / (setup["payload_bytes"] / 5000), 1))
    m("VPirNttFactor", num(per_plain / (n_ring // 2 * 3), 1))
    m("VPirChunkFactor", num(setup["stored_plaintext_bytes"] / per_plain / 5000, 2))
    m("VResidentPirUsd", usd(resident_memory_cost_per_month(setup["stored_plaintext_bytes"], p=prices)))
    e = pd.read_csv(require(V3 / "encrypted_database.csv"))
    ckks_store = e[(e["mode"] == "ct_x_pt") & (e.documents == 10000)].server_storage_bytes.median()
    m("VResidentCkksTenKUsd", usd(resident_memory_cost_per_month(ckks_store, p=prices)))
    m("VResidentCkksTenKMB", sig(ckks_store / 1e6))
    return one


def exposure():
    files = sorted(V3.glob("exposure_audit_auditfix_*.json"))
    if len(files) < 3:
        raise SystemExit("re-executed exposure audits (exposure_audit_auditfix_*.json) missing")
    per = {}
    for f in files:
        for x in json.loads(f.read_text()):
            for ep, e in x["endpoints"].items():
                agg = per.setdefault(ep, {"requests": 0, "saw_query_text": 0, "saw_indices": 0})
                for k in agg:
                    agg[k] += e[k]
    m("VPlainReq", ints(per["/plain_search"]["requests"]))
    m("VPlainText", ints(per["/plain_search"]["saw_query_text"]))
    m("VSearchReq", ints(per["/search"]["requests"]))
    m("VSearchText", ints(per["/search"]["saw_query_text"] + per["/search"]["saw_indices"]))
    m("VPirReq", ints(per["/pir"]["requests"]))
    m("VPirText", ints(per["/pir"]["saw_query_text"] + per["/pir"]["saw_indices"]))
    m("VRecordsReq", ints(per["/records"]["requests"]))
    m("VRecordsIdx", ints(per["/records"]["saw_indices"]))
    assert per["/plain_search"]["saw_query_text"] == per["/plain_search"]["requests"], per
    # the superseded audit (JSON-escaped matching) and the number of FiQA questions it could miss
    old = json.loads(require(V3 / "exposure_audit_fiqa_rerun_abc.json").read_text())[0]["endpoints"]["/plain_search"]
    m("VOldAuditSaw", old["saw_query_text"])
    m("VOldAuditReq", old["requests"])
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from v3_common import corpus_at
    texts = [q["text"] for q in corpus_at("fiqa", None)["queries"]]
    m("VEscapedQueries", sum(json.dumps(t)[1:-1] != t for t in texts))
    m("VFiqaQueryCount", len(texts))


def quality():
    q = pd.read_csv(require(V3 / "quality_by_dimension.csv"))
    q = q[q.family == "ALL"]
    for corpus, size, tag in (("email", 1000, "MidEmail"), ("email", 10000, "BigEmail"), ("memory", 2000, "Memory"),
                              ("fiqa", 5000, "Fiqa")):
        x = q[(q.corpus == corpus) & (q["size"] == size)].set_index("dimension")
        for dim, w in ((64, "SixtyFour"), (256, "TwoFiftySix"), (768, "Full")):
            m(f"VNdcg{tag}{w}", num(x.loc[dim, "ndcg10"], 3))
        m(f"VNdcgLoss{tag}", pct(1 - x.loc[256, "ndcg10"] / x.loc[768, "ndcg10"], 1))
        m(f"VNdcgCI{tag}", f"[{num(x.loc[256, 'ndcg10_ci_low'], 3)}, {num(x.loc[256, 'ndcg10_ci_high'], 3)}]")
    s = pd.read_csv(require(V3 / "structured_tasks.csv"))
    exact = s[s.exact]
    m("VStructExact", len(exact))
    m("VStructTotal", len(s))
    m("VStructMaxMs", num(s[~s.task.str.contains("date\\+category only")].latency_ms_median.max(), 2))
    loose = s[s.task.str.contains("date\\+category only")]
    m("VLoosePrecMin", num(loose.precision.min(), 2))
    m("VLoosePrecMax", num(loose.precision.max(), 2))


def pir():
    p = pd.read_csv(require(V3 / "pir_scaling.csv"))
    big = p[p.layout.str.startswith("large")].set_index("records")
    small = p[p.layout.str.startswith("small")].set_index("records")
    for M_, w in ((100, "Hundred"), (1000, "Thousand"), (4096, "FourK")):
        m(f"VPirLarge{w}Ms", sig(big.loc[M_, "server_ms"]))
    for M_, w in ((100, "Hundred"), (1000, "Thousand"), (10000, "TenK")):
        m(f"VPirSmall{w}Ms", sig(small.loc[M_, "server_ms"]))
        m(f"VPirSmall{w}PerCol", int(small.loc[M_, "records_per_column"]))
    m("VPirUpKB", kb(p.upload_bytes.median()))
    m("VPirDownKB", kb(p.download_bytes.median()))
    m("VPirBudget", int(p.min_noise_budget_bits.min()))
    m("VPirAllExact", "every" if bool(p.all_exact.all()) else "NOT every")
    m("VPirFetches", ints(p.fetches.sum()))
    m("VPirStoredLargeFourKGB", sig(big.loc[4096, "stored_plaintext_bytes"] / 2 ** 30))
    m("VPirPrecomputeFourK", sig(big.loc[4096, "precompute_s"]))
    m("VPirKeygenMs", sig(p.keygen_ms.median()))
    m("VPirQueryMs", sig(p.query_ms.median()))
    m("VPirDecodeMs", sig(p.decode_ms.median()))
    per_fetch = p.upload_bytes.median() + p.download_bytes.median()
    per_record = (big.full_download_bytes / big.index.to_series()).mean()
    m("VFiqaRecordBytes", ints(per_record))
    m("VPirBreakOne", ints(per_fetch / per_record))
    m("VPirBreakFive", ints(5 * per_fetch / per_record))
    ratio = big.loc[4096, "server_ms"] / big.loc[1000, "server_ms"]
    m("VPirScaleRatio", num(ratio, 1))
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Single-record PIR fetch (median of 5; every fetch decoded exactly and its Merkle proof "
             r"verified). Records per column is how many padded records share one BFV column. "
             r"\emph{Download} is the size of the whole corpus without padding.}\label{tab:pir}",
             r"\setlength{\tabcolsep}{3.5pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Layout & $M$ & Rec./col. & Server (ms) & Up/Down (KB) & Stored (MB) & Download (MB) \\", r"\midrule"]
    for name, t in (("FiQA, 12{,}288\\,B", big), ("Email, packed", small)):
        for M_, r in t.iterrows():
            lines.append(f"{name} & {ints(M_)} & {int(r.records_per_column)} & {sig(r.server_ms)} & "
                         f"{kb(r.upload_bytes)}/{kb(r.download_bytes)} & {sig(r.stored_plaintext_bytes / 1e6)} & "
                         f"{mb(r.full_download_bytes)} \\\\")
            name = ""
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES / "pir.tex").write_text("\n".join(lines) + "\n")
    return big


def encdb():
    e = pd.read_csv(require(V3 / "encrypted_database.csv"))
    g = e.groupby(["mode", "documents"])
    med = g.median(numeric_only=True)
    for M_, w in ((1000, "Thousand"), (10000, "TenK")):
        pt, ct = med.loc[("ct_x_pt", M_)], med.loc[("ct_x_ct", M_)]
        m(f"VEncPt{w}Ms", sig(pt.eval_ms))
        m(f"VEncCt{w}Ms", sig(ct.eval_ms))
        m(f"VEncRatio{w}", num(ct.eval_ms / pt.eval_ms, 1))
        m(f"VEncUpload{w}MB", sig(ct.upload_bytes / 1e6))
        m(f"VEncStorePt{w}MB", sig(pt.server_storage_bytes / 1e6))
        m(f"VEncStoreCt{w}MB", sig(ct.server_storage_bytes / 1e6))
        m(f"VEncPrep{w}S", sig(ct.preprocess_s))
    m("VEncRelinKB", kb(med.relin_key_bytes.max()))
    m("VEncMaxErr", sci(e.max_abs_error.max(), 1))
    m("VEncTopTen", "all" if bool(e.top10_same.all()) else "NOT all")
    m("VEncQueries", int(g.size().min()))


def daily(prices: Prices, one: dict, big: pd.DataFrame):
    a = json.loads(require(V3 / "daily_privacy_audit.json").read_text())
    std = [x for x in a if "hidden" not in x["day"]]
    hid = [x for x in a if "hidden" in x["day"]][0]
    m("VDailyTasks", ints(sum(x["tasks"] for x in std)))
    m("VDailySensitive", ints(sum(x["sensitive_tasks"] for x in std)))
    m("VDailyLeaks", sum(x["sensitive_texts_seen_by_provider"] for x in a))
    m("VDailyAlsoPublic", sum(len(x["sensitive_texts_also_issued_as_public_tasks"]) for x in a))
    m("VDailyHeld", sum(x["hide_access_tasks_held"] for x in std))
    m("VDailyHidden", sum(x["hide_access_tasks"] for x in std))
    m("VHiddenDayD", hid["hide_access_tasks_routed_D"])
    m("VHiddenDayPir", hid["pir_requests"])
    d = pd.read_csv(require(V3 / "daily_decisions.csv"))
    st = d[~d.day.str.contains("hidden")]
    counts = st.arch.value_counts()
    for arch in ARCH:
        m(f"VDailyRouted{LETTER[arch]}", ints(counts.get(arch, 0)))
    m("VDailyRoutedHeld", ints(counts.get("held", 0)))
    m("VDailyEscalated", ints(int(st.escalated.sum())))
    dd = d[d.arch == "D_ckks_pir"]
    m("VHiddenDayDLat", sig(dd.latency_ms.median()))
    m("VHiddenDayDVerified", "all" if bool((dd.records_verified == 5).all()) else "NOT all")
    m("VReplicaAllLocal", "every" if bool((st.arch_if_replica.isin(["B_local", "held"])).all()) else "NOT every")
    m("VReplicaHeld", ints(int((st.arch_if_replica == "held").sum())))

    p = pd.read_csv(require(V3 / "daily_policies.csv"))
    names = {"hybrid_S1": "Hybrid (no replica)", "hybrid_S1_hidden10s": "Hybrid, 10\\,s for hidden access",
             "hybrid_S2_replica": "Hybrid (local replica)", "all_conventional": "All conventional (A)",
             "all_local": "All local (B)", "all_encrypted": "All encrypted (D)$^\\ast$"}
    x = p[(p.n == 100) & (p.share == 0.5)].set_index("policy")
    for pol, tag in (("hybrid_S1", "Hybrid"), ("hybrid_S1_hidden10s", "HybridHidden"), ("hybrid_S2_replica", "Replica"),
                     ("all_conventional", "Conv"), ("all_encrypted", "AllEnc")):
        m(f"VMonth{tag}", usd(30 * x.loc[pol, "cost_usd_day"]))
        m(f"VViol{tag}", int(x.loc[pol, "violations"]))
    resident = float(json.loads((V3 / "architectures_one_time_fiqa_rerun_d.json").read_text())[0]
                     ["pir_layout"]["setup"]["stored_plaintext_bytes"])
    res_usd = resident_memory_cost_per_month(resident, p=prices)
    m("VResidentOverHybrid", ints(res_usd / (30 * x.loc["hybrid_S1", "cost_usd_day"])))
    m("VResidentOverAllEnc", ints(res_usd / (30 * x.loc["all_encrypted", "cost_usd_day"])))
    m("VRatioAllEncHybrid", num(x.loc["all_encrypted", "cost_usd_day"] / x.loc["hybrid_S1", "cost_usd_day"], 0))
    m("VRatioHybridConv", num(x.loc["hybrid_S1", "cost_usd_day"] / x.loc["all_conventional", "cost_usd_day"], 1))
    m("VAllEncUnsupported", int(x.loc["all_encrypted", "unsupported"]))
    m("VAllEncServerS", sig(x.loc["all_encrypted", "server_cpu_s"]))
    m("VHybridServerS", sig(x.loc["hybrid_S1", "server_cpu_s"]))
    big500 = p[(p.n == 500) & (p.share == 0.5)].set_index("policy")
    m("VMonthHybridFiveHundred", usd(30 * big500.loc["hybrid_S1", "cost_usd_day"]))
    m("VMonthAllEncFiveHundred", usd(30 * big500.loc["all_encrypted", "cost_usd_day"]))

    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{\emph{Modelled} daily totals for 100 tasks at $s=0.5$, from per-query measurements and "
             r"\cref{eq:cost}. \emph{Viol.}: tasks whose policy forbids what the provider would observe. "
             r"\emph{Held}: no architecture met every constraint. \emph{Unsup.}: the architecture cannot run the "
             r"task. $^\ast$Personal semantic tasks priced with the measured ct$\times$ct search of "
             r"\cref{sec:results:encdb}; structured tasks unsupported.}\label{tab:policies}",
             r"\setlength{\tabcolsep}{3pt}\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Policy & Viol. & Held & Unsup. & Prov.\ CPU (s) & Bytes (MB) & USD/month \\", r"\midrule"]
    for pol in names:
        r = x.loc[pol]
        lines.append(f"{names[pol]} & {int(r.violations)} & {int(r.held)} & {int(r.unsupported)} & "
                     f"{sig(r.server_cpu_s) if r.server_cpu_s else '0'} & "
                     f"{sig(r.upload_mb + r.download_mb) if (r.upload_mb + r.download_mb) else '0'} & "
                     f"{usd(30 * r.cost_usd_day)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES / "policies.tex").write_text("\n".join(lines) + "\n")

    # ---- break-even (modelled) --------------------------------------------------------------
    arch = pd.read_csv(V3 / "architectures_combined.csv")
    arch = arch[(arch.corpus == "fiqa") & (arch.dimension == 256)]

    def per_query(a):
        x = arch[arch.arch == a]
        return cost(Usage(x.server_cpu_ms.median(), x.client_cpu_ms.median(), x.upload_bytes.median(),
                          x.download_bytes.median()), prices)["total"]

    c_q, d_q = per_query("C_ckks"), per_query("D_ckks_pir")
    bulk = one[("fiqa", 5000)]["bulk_download_bytes"]
    bulk_usd = cost(Usage(0, 0, 0, bulk), prices)["total"]
    m("VBulkUsd", usd(bulk_usd))
    m("VCQueryUsd", usd(c_q))
    m("VDQueryUsd", usd(d_q))
    m("VBreakReplicaC", ints(math.ceil(bulk_usd / c_q)))
    m("VBreakReplicaD", ints(max(1, math.ceil(bulk_usd / d_q))))
    cq = arch[arch.arch == "C_ckks"]
    m("VBreakReplicaCBytes", ints(math.ceil(bulk / (cq.upload_bytes.median() + cq.download_bytes.median()))))
    # PIR alone vs download, as the corpus grows: per-record server time from the largest layout
    ms_per_record = big.loc[4096, "server_ms"] / 4096
    m("VPirMsPerRecord", num(ms_per_record * 1e3, 0))
    rows = []
    for M_ in (5_000, 100_000, 1_000_000):
        dl = cost(Usage(0, 0, 0, M_ * float(big.full_download_bytes.iloc[-1] / big.index[-1])), prices)["total"]
        pir5 = cost(Usage(5 * ms_per_record * M_, 0, 5 * big.upload_bytes.median(), 5 * big.download_bytes.median()),
                    prices)["total"]
        rows.append((M_, dl, pir5, dl / pir5))
    m("VPirExtrapBreakMillion", ints(math.ceil(rows[-1][3])))
    m("VPirExtrapBreakFiveK", ints(max(1, math.ceil(rows[0][3]))))
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{\emph{Modelled} break-even between downloading a copyable public corpus once and querying "
             r"it privately. PIR server time is extrapolated linearly from the measured $M=4096$ layout "
             rf"({num(ms_per_record * 1e3, 0)}\,\textmu s per record per fetch); rows above $M=4096$ are "
             r"extrapolations. A query fetches 5 records.}\label{tab:breakeven}",
             r"\setlength{\tabcolsep}{4pt}\resizebox{\columnwidth}{!}{\begin{tabular}{rrrr}", r"\toprule",
             r"$M$ & Download once & PIR, one query & Queries to break even \\", r"\midrule"]
    for M_, dl, p5, q in rows:
        lines.append(f"{ints(M_)} & {usd(dl)} & {usd(p5)} & {ints(max(1, math.ceil(q)))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TABLES / "breakeven.tex").write_text("\n".join(lines) + "\n")


def prices_macros(prices: Prices):
    m("VPriceCpu", f"{prices.server_vcpu_hour:.5f}".rstrip("0"))
    m("VPriceEgress", f"{prices.egress_per_gb:.2f}")


def v1_numbers():
    s = pd.read_csv(require(V1 / "scalability.csv"))
    s = s[s.document_count == s.document_count.max()].set_index("method")
    m("VVoneMaxDocs", ints(s.document_count.iloc[0]))
    m("VVoneDiagMs", sig(s.loc["diagonal", "server_eval_ms_median"]))
    m("VVonePackedMs", sig(s.loc["packed", "server_eval_ms_median"]))
    m("VVoneNaiveMs", sig(s.loc["naive", "server_eval_ms_median"]))


def snark():
    s = pd.read_csv(require(ROOT / "experiments" / "polynomial_proof" / "results" / "snark_bench.csv"))
    m("VSnarkAllVerified", "all" if bool(s.all_verified.astype(str).str.lower().eq("true").all()) else "NOT all")
    m("VSnarkProofs", ints(s.reps.sum()))
    pm = s[(s.circuit == "polymul") & (s.q_bits == 32)].set_index("n")
    top = pm.loc[pm.index.max()]
    m("VSnarkMaxN", ints(pm.index.max()))
    m("VSnarkConstraints", ints(top.constraints))
    m("VSnarkProveS", num(top.prove_ms / 1e3, 2))
    m("VSnarkVerifyMs", num(top.verify_ms, 2))
    m("VSnarkProofBytes", int(top.proof_bytes))
    m("VSnarkPkMB", sig(top.pk_bytes / 1e6))
    m("VSnarkSetupS", sig(top.setup_ms / 1e3))
    m("VSnarkRssMB", ints(top.peak_rss_mb))
    # ANALYTIC extrapolation: the circuit has N^2 multiplication constraints
    m("VSnarkExtrapEightK", sig(top.constraints * (8192 / pm.index.max()) ** 2 / 1e6))
    ct = s[s.circuit == "ctptmul"].set_index("n")
    m("VSnarkCtN", ints(ct.index.max()))
    m("VSnarkCtConstraints", ints(ct.loc[ct.index.max(), "constraints"]))
    m("VSnarkCtProveMs", sig(ct.loc[ct.index.max(), "prove_ms"]))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    prices = Prices()
    workloads()
    integrity_v2()
    rerun_rule()
    one = architectures(prices)
    exposure()
    quality()
    big = pir()
    encdb()
    daily(prices, one, big)
    prices_macros(prices)
    v1_numbers()
    snark()
    out = ["% Generated by paper/make_numbers.py from results/ -- do not edit by hand."]
    out += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (TABLES / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {len(macros)} macros and tables to {TABLES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
