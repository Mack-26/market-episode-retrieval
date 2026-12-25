"""Phase-3 final: markdown tables for the research log, built from the val-B and test output CSVs (no computation).

python p3_logtables.py <valcheck_dir> <final3_dir>
"""
import sys
from pathlib import Path

import pandas as pd

V, T = Path(sys.argv[1]), Path(sys.argv[2])
POOL, F1, FLAT = "Pool-herd (query-blind)", "PredVol kernel +wk0.5", "Flat-future prior"
VOB = {"raw": F1, "resc": "PredVol-match +herd400"}
ROWS = ["Random", "FHS (10 train futures)", POOL, FLAT, "Calm prior", "Hub-shape prior", "r1_prior [original]",
        "r1_prior [scalefree]", "BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG",
        "r4_symctx_orglv [original]", "r2_es_obs [original]", "r9_es_raw [original]", "r9_es_resc [original]",
        "r6_std_law [original]", "BM25 +herd250", "BM25 +wr400", "Vol-match +herd300", "Vol-match +wr400",
        "PredVol-match +herd250", "PredVol-match +herd400", "TS-RAG (price) +herd250", "TS-RAG (price) +herd400",
        "Cross-RAG +herd400", "Cross-RAG +herd300", "r4_symctx_orglv [original] +herd50",
        "r4_symctx_orglv [original] +herd200", "r4_symctx_orglv [original] +herd400", "r6_std_law [original] +wr50",
        "r6_std_law [original] +herd200", "r2_es_obs [original] +ws2.0", "r9_es_raw [original] +wsnat",
        "r9_es_resc [original] +herd250", F1, "r2_es_obs [original] +wsnat"]
NICK = {F1: "**F1** PredVol kernel +wk0.5", "r2_es_obs [original] +wsnat": "**F2** r2_es_obs +wsnat"}


def ci(c, view, m, ref, sub, sc):
    r = c[(c.view == view) & (c.method == m) & (c.ref == ref) & (c.subset == sub) & (c.score == sc)]
    if not len(r):
        return "–"
    r = r.iloc[0]
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"


out = []
for view in ("raw", "resc"):
    for tag, d in (("val-B", V / "tables_valB"), ("test", T / "tables_test")):
        s = pd.read_csv(d / "p3_summary.csv")
        c = pd.read_csv(d / "p3_ci.csv")
        s = s[s.view == view].set_index("method")
        out.append(f"\n**{view} view, {tag} ({int(s.queries.iloc[0])} queries), k = 10.** "
                   f"Best baseline = Vol-only best ({VOB[view]}); prior = Flat-future prior. * = val-A-tuned for this view.\n")
        out.append("| Method | nES@10 | ratio of sums | sES@10 | Q4 nES | Q4 sES | vs best baseline nES | vs best baseline sES "
                   "| vs Flat prior nES | vs Flat prior sES | Q4 vs best baseline nES | Q4 vs Flat prior nES | vs Pool-herd nES | vs Pool-herd sES |")
        out.append("|---" * 14 + "|")
        for m in ROWS:
            if m not in s.index:
                continue
            r = s.loc[m]
            nm = NICK.get(m, m) + (" *" if r.tuned_for_view else "")
            out.append(f"| {nm} | {r.nES10:.3f} | {r.nES10_ratio_sums:.3f} | {r.sES10:.3f} | {r.nES10_Q4:.3f} | {r.sES10_Q4:.3f} | "
                       f"{ci(c, view, m, VOB[view], 'all', 'nES')} | {ci(c, view, m, VOB[view], 'all', 'sES')} | "
                       f"{ci(c, view, m, FLAT, 'all', 'nES')} | {ci(c, view, m, FLAT, 'all', 'sES')} | "
                       f"{ci(c, view, m, VOB[view], 'Q4', 'nES')} | {ci(c, view, m, FLAT, 'Q4', 'nES')} | "
                       f"{ci(c, view, m, POOL, 'all', 'nES')} | {ci(c, view, m, POOL, 'all', 'sES')} |")

# label sets: summary val-B vs test, then Q4 CIs
out.append("\n**Label sets, val-B vs test** (nDCG@10; blind / baseline / aware picks frozen on val-A; CIs date-clustered, 10,000, "
           "rng 9651; 'sound' = baseline - blind CI > 0; 'blind wins' = aware - blind CI < 0).\n")
out.append("| Labels | split | Random | blind pick: nDCG | baseline pick: nDCG | baseline - blind | sound | aware pick: nDCG | aware - blind "
           "| blind wins? | Q4: baseline - blind | Q4: aware - blind | tau vs raw nES@10 (all / plain) |")
out.append("|---" * 13 + "|")
for tag, d in (("val-B", V / "labels_val"), ("test", T / "labels_test")):
    pass
sv = pd.read_csv(V / "labels_val/p3_label_summary.csv").set_index("labels")
st = pd.read_csv(T / "labels_test/p3_label_summary.csv").set_index("labels")
cv = pd.read_csv(V / "labels_val/p3_ndcg_ci.csv")
ct = pd.read_csv(T / "labels_test/p3_ndcg_ci.csv")


def q4(c, n, m, blind):
    r = c[(c.labels == n) & (c.method == m) & (c.ref == f"blind pick: {blind}") & (c.subset == "Q4")]
    if not len(r):
        return "–"
    r = r.iloc[0]
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"


for n in st.index:
    for tag, s, c in (("val-B", sv, cv), ("test", st, ct)):
        r = s.loc[n]
        out.append(f"| {n}{' (primary)' if r.primary else ''} | {tag} | {r.random:.3f} | {r.blind_pick}: {r.blind:.3f} | "
                   f"{r.baseline_pick}: {r.baseline:.3f} | {r.baseline_minus_blind:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | "
                   f"{'yes' if r.sound else 'no'} | {r.aware_pick}: {r.aware:.3f} | {r.aware_minus_blind:+.3f} "
                   f"[{r.aware_lo:+.3f}, {r.aware_hi:+.3f}] | {r.blind_wins} | {q4(c, n, r.baseline_pick, r.blind_pick)} | "
                   f"{q4(c, n, r.aware_pick, r.blind_pick)} | {r.tau_all:.2f} / {r.tau_plain:.2f} |")

# nDCG of the set-level finalists and references under each label set (test, all and Q4)
nd = pd.read_csv(T / "labels_test/p3_ndcg.csv")
LS = list(st.index)
keep = ["Random", POOL, FLAT, "Central prior", "Hub-shape prior", "Blind-GBM", "BM25", "TS-RAG (price)", "Cross-RAG",
        "Vol-match", "PredVol-match", F1, "r2_es_obs [original] +wsnat", "r4_symctx_orglv [original]",
        "r4_symctx_orglv [original] +herd200", "r2_resid_lam [original]", "r2_resid_sm [scalefree]", "r1_fa [original]",
        "r1_fa [scalefree]", "r1_fa_noctx [original]"]
for col, title in (("ndcg10", "all queries"), ("ndcg10_Q4", "Q4 queries")):
    pv = nd.pivot(index="method", columns="labels", values=col)[LS]
    out.append(f"\n**nDCG@10 on test, {title}** (full table with CIs vs the blind and baseline picks: labels_test/p3_ndcg*.csv)\n")
    out.append("| Method | " + " | ".join(LS) + " |")
    out.append("|---" * (len(LS) + 1) + "|")
    for m in keep:
        if m in pv.index:
            out.append(f"| {NICK.get(m, m)} | " + " | ".join(f"{pv.loc[m, c]:.3f}" for c in LS) + " |")
print("\n".join(out))
