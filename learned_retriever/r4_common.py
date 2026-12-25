"""Round 4 helpers shared by r4_tables.py (selection on E11-A) and r4_confirm.py (E11-B): read the
forecast_eval outputs of several stage folders for one subset and herd N, and paired CIs across files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retrieval_metrics import paired_boot

BASES = ["BM25", "Vol-match", "PredVol-match", "TS-RAG (price)", "Cross-RAG"]
METS = {"es": "plain ES", "es_fair": "fair ES", "crps": "CRPS"}


def tag(subset, n, pool="esval"):
    return f"{pool}_{subset}_h{n}"


class Stage:
    """Everything forecast_eval wrote for one subset and N, merged over stage folders (first folder wins)."""

    def __init__(self, dirs, subset, n, pool="esval"):
        self.n = n
        t = tag(subset, n, pool)
        fc, sd, pq, ci = [], [], [], []
        seen = set()
        for d in dirs:
            d = Path(d)
            if not (d / f"forecast_{t}.csv").exists():
                continue
            f = pd.read_csv(d / f"forecast_{t}.csv")
            f = f[f.variant == "mean"]
            new = [m for m in f.method.unique() if m not in seen]
            fc.append(f[f.method.isin(new)])
            s = pd.read_csv(d / f"forecast_{t}_seeds.csv")
            sd.append(s[s.method.isin(new)])
            p = pd.read_csv(d / f"forecast_{t}_per_query.csv.gz")
            pq.append(p[p.method.isin(new)])
            c = pd.read_csv(d / f"forecast_{t}_ci.csv")
            ci.append(c[c.method.isin(new)])
            seen.update(new)
        assert fc, f"no forecast_{t}.csv in {dirs}"
        self.fc = pd.concat(fc).set_index(["method", "subset"])
        self.seeds = pd.concat(sd).set_index(["method", "subset", "metric"])
        p = pd.concat(pq)
        self.pq = {m: g.set_index("query_id").sort_index() for m, g in p.groupby("method")}
        self.ci = pd.concat(ci).set_index(["method", "vs", "subset"])
        self.methods = list(dict.fromkeys(pd.concat(fc).method))
        clim = self.pq["Climatology"]
        self.q4 = clim.q4.astype(bool).to_numpy()
        self.clim = {met: {"all": clim[met].mean(), "Q4": clim[met][self.q4].mean()} for met in METS}

    def skill(self, m, met, sub):
        return float(self.fc.loc[(m, sub), f"{met}_skill"])

    def seed_skills(self, m, met, sub):
        if (m, sub, met) in self.seeds.index:
            r = self.seeds.loc[(m, sub, met)]
            return [float(r[f"skill_s{j}"]) for j in range(int(r.n_seeds))]
        return [self.skill(m, met, sub)]

    def per_query(self, m, met, sub):
        v = self.pq[m][met].to_numpy()
        return v if sub == "all" else v[self.q4]


def cross_ci(sa, ma, sb, mb, met, sub):
    """Paired bootstrap CI of method ma (stage sa) vs mb (stage sb) in skill units (positive = ma better), plus
    the per-seed skill differences and whether all seeds sit on the same side."""
    assert (sa.pq[ma].index == sb.pq[mb].index).all()
    clim = sa.clim[met][sub]
    d, lo, hi = paired_boot(sa.per_query(ma, met, sub) - sb.per_query(mb, met, sub))
    base = float(np.mean(sb.seed_skills(mb, met, sub)))
    ds = [x - base for x in sa.seed_skills(ma, met, sub)]
    same = all(x > 0 for x in ds) or all(x < 0 for x in ds)
    return {"d": -d / clim, "lo": -hi / clim, "hi": -lo / clim, "seeds": ds, "same_side": bool(same)}


def fmt(r, star=True):
    s = "*" if (star and r["same_side"] and len(r["seeds"]) > 1) else ""
    return f"{r['d']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{s}"


def ndcg_rows(eval_dir):
    """evaluate.py outputs of one herd N: summary.json and seed-averaged per-query nDCG@10 per label set."""
    eval_dir = Path(eval_dir)
    summ = json.loads((eval_dir / "summary.json").read_text())
    pq = {}
    for lab in ("original", "scalefree"):
        p = pd.read_csv(eval_dir / f"per_query_{lab}.csv", usecols=["query_id", "query_split", "vol_quartile", "method", "ndcg@10"])
        p = p[p.query_split == "val"]
        p["model"] = np.where(p.method.str.contains(r"\] s\d+$"), p.method.str.rsplit(" ", n=1).str[0], p.method)
        pq[lab] = p.groupby(["query_id", "model"])["ndcg@10"].mean().unstack()
    return summ, pq


def ndcg_ci(pa, ma, pb, mb):
    d = (pa[ma] - pb[mb]).dropna()
    return {"diff": float(d.mean()), "ci_low": float(d.mean() - 1.96 * d.sem()), "ci_high": float(d.mean() + 1.96 * d.sem())}
