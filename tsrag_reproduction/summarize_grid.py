"""Compare the bar-size x window configurations (results/agg/<config>/) and the mixed-duration pool.

Writes results/agg/grid_summary.csv (one row per configuration and split) and prints markdown
tables. Differences are paired per query with a normal 95% CI, as everywhere else.

Run locally: python summarize_grid.py [results_dir]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
CONFIGS = ["b1m_q5", "b1m_q15", "b1m_q30", "b1m_q60", "b5m_q3", "b5m_q6", "b5m_q12", "b5m_q24", "b15m_q4", "b15m_q8"]
Q4 = "Q4 (most volatile)"
METHODS = ["TS-RAG (price)", "TS-RAG (ret)", "BM25", "Vol-match"]


def parse(cfg):
    bar, q = cfg[1:].split("m_q")
    return int(bar), int(q), int(bar) * int(q)


def gain(w, m, ref="Random"):
    d = (w[m] - w[ref]).dropna()
    return d.mean(), d.mean() - 1.96 * d.sem(), d.mean() + 1.96 * d.sem()


rows = []
for cfg in CONFIGS:
    d = R / "agg" / cfg
    bar, q, minutes = parse(cfg)
    info = json.loads((d / "episodes_build_info.json").read_text())
    sf_cfg = json.loads((d / "label_config_scalefree.json").read_text())
    fc = pd.read_csv(d / "retrieval_forecast.csv")
    for split in ("val", "test"):
        r = {"config": cfg, "bar_min": bar, "query_bars": q, "window_min": minutes, "split": split,
             "episodes": sum(v for k, v in info["n_episodes_by_split"].items()),
             "coverage": info["n_windows_all_bins_observed"] / info["n_windows_theoretical_full_calendar"],
             "flat_future_share": sf_cfg.get("n_flat_future_episodes", 0) / max(1, sum(info["n_episodes_by_split"].values()))}
        for ls in ("original", "scalefree"):
            pq = pd.read_csv(d / f"per_query_{ls}.csv")
            sp = pq[pq.query_split == split]
            w = sp.pivot(index="query_id", columns="method", values="ndcg@10")
            rq = sp[sp.method == "Random"].set_index("query_id")
            q4 = rq.vol_quartile.reindex(w.index) == Q4
            r[f"{ls}:random"] = w.Random.mean()
            r[f"{ls}:g3_Q1"] = rq[rq.vol_quartile == "Q1 (calmest)"].n_grade3.mean()
            r[f"{ls}:g3_Q4"] = rq[rq.vol_quartile == Q4].n_grade3.mean()
            for m in METHODS:
                mu, lo, hi = gain(w, m)
                r[f"{ls}:{m}"], r[f"{ls}:{m}:lo"], r[f"{ls}:{m}:hi"] = mu, lo, hi
                mu, lo, hi = gain(w[q4], m)
                r[f"{ls}:{m}:Q4"], r[f"{ls}:{m}:Q4lo"], r[f"{ls}:{m}:Q4hi"] = mu, lo, hi
            ir = pd.read_csv(d / f"retrieval_models_per_query_{ls}.csv")
            wi = ir[ir.query_split == split].pivot(index="query_id", columns="method", values="ndcg@10")
            best = max((gain(wi, m, "BM25") + (m,) for m in wi.columns if m not in ("BM25", "Random", "TS-RAG (price)")),
                       key=lambda t: t[0])
            r[f"{ls}:best_ir"], r[f"{ls}:best_ir_gain"], r[f"{ls}:best_ir_lo"], r[f"{ls}:best_ir_hi"] = best[3], *best[:3]
            scr = pd.read_csv(d / f"feature_screen_{ls}.csv")
            feats = scr[~scr.ranker.isin(["BM25", "TS-RAG (price)"])]
            top = feats.sort_values("vs_random", ascending=False).iloc[0]
            r[f"{ls}:top_feature"], r[f"{ls}:top_feature_gain"] = top.ranker, top.vs_random
            r[f"{ls}:n_sig_features"] = int((feats.ci_low > 0).sum())
        f = fc[fc.split == split].set_index(["variant", "method"])
        real = [m for m in ("TS-RAG (price)", "BM25", "Vol-match")]
        r["hit_best"] = max(f.loc[("mean", m), "hit_rate"] for m in real)
        r["hit_random"] = f.loc[("mean", "Random"), "hit_rate"]
        r["hit_oracle_sf"] = f.loc[("mean", "Oracle (scale-free)"), "hit_rate"]
        r["volic_bm25"] = f.loc[("mean", "BM25"), "vol_ic"]
        r["volic_random_scaled"] = f.loc[("vol-scaled", "Random"), "vol_ic"]
        r["mse_skill_best"] = max(f.loc[(v, m), "mse_skill"] for v in ("mean", "vol-scaled") for m in real)
        rows.append(r)

g = pd.DataFrame(rows)
g.to_csv(R / "agg/grid_summary.csv", index=False)


def fmt(m, lo, hi):
    star = "" if lo <= 0 <= hi else "*"
    return f"{m:+.4f}{star}"


for split in ("val", "test"):
    t = g[g.split == split].set_index("config")
    print(f"\n#### {split}: coverage and relevant candidates\n")
    print("| config | bar | window | episodes | coverage | flat futures | orig. grade-3 Q1 / Q4 | scale-free grade-3 Q1 / Q4 |")
    print("|---|---|---|---|---|---|---|---|")
    for c, r in t.iterrows():
        print(f"| {c} | {r.bar_min} min | {r.window_min} min | {r.episodes:,} | {r.coverage:.1%} | {r.flat_future_share:.1%} | "
              f"{r['original:g3_Q1']:.1f} / {r['original:g3_Q4']:.1f} | {r['scalefree:g3_Q1']:.1f} / {r['scalefree:g3_Q4']:.1f} |")
    for ls in ("original", "scalefree"):
        print(f"\n#### {split}, {ls} labels: nDCG@10 gain over Random (* = 95% CI excludes 0); Q4 = most volatile quartile\n")
        print("| config | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match | BM25 on Q4 | best IR model vs BM25 | top single feature | # features sig. |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for c, r in t.iterrows():
            cells = [fmt(r[f"{ls}:{m}"], r[f"{ls}:{m}:lo"], r[f"{ls}:{m}:hi"]) for m in METHODS]
            print(f"| {c} | {r[f'{ls}:random']:.4f} | " + " | ".join(cells) +
                  f" | {fmt(r[f'{ls}:BM25:Q4'], r[f'{ls}:BM25:Q4lo'], r[f'{ls}:BM25:Q4hi'])}"
                  f" | {r[f'{ls}:best_ir']} {fmt(r[f'{ls}:best_ir_gain'], r[f'{ls}:best_ir_lo'], r[f'{ls}:best_ir_hi'])}"
                  f" | {r[f'{ls}:top_feature']} {r[f'{ls}:top_feature_gain']:+.4f} | {r[f'{ls}:n_sig_features']} |")
    print(f"\n#### {split}: retrieval as a forecast (top 10)\n")
    print("| config | hit rate best real / Random / scale-free oracle | vol IC BM25 / Random vol-scaled | best MSE skill |")
    print("|---|---|---|---|")
    for c, r in t.iterrows():
        print(f"| {c} | {r.hit_best:.3f} / {r.hit_random:.3f} / {r.hit_oracle_sf:.3f} | {r.volic_bm25:.3f} / "
              f"{r.volic_random_scaled:.3f} | {r.mse_skill_best:+.4f} |")

# ---- mixed pool --------------------------------------------------------------------------------
mx = json.loads((R / "mixed/mixed_summary.json").read_text())
print("\n#### mixed-duration pool\n")
print("n_episodes:", mx["n_episodes"])
for split in ("val", "test"):
    s = mx[split]
    print(f"\n{split} overall:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in s["overall"].items()})
    print(f"{split} vs Random:", {k: (round(v['diff'], 4), round(v['ci_low'], 4), round(v['ci_high'], 4)) for k, v in s["vs_random"].items()})
    print(f"{split} nDCG@10 by query duration:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in s["ndcg10_by_query_duration"].items()})
    print(f"{split} P(grade>=2) query dur x cand dur:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in s["relevance_rate_qdur_x_cdur"].items()})
