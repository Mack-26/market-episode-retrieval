"""Round 5 check: e20_ci.csv shows the same iid and clustered CI for fhs x predvol N200 vs the pick on plain ES all.
Recompute both from the per-query arrays, with a few bootstrap seeds, to see whether that is a coincidence.

python r5_cicheck.py <si650_root> <param_dir> <fe_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

si650, pdir, fdir = (Path(a).expanduser() for a in sys.argv[1:4])
ep = pd.read_parquet(si650 / "data/processed/episodes/q12_h12/episodes.parquet",
                     columns=["episode_id", "session_date"]).set_index("episode_id")
fe = pd.read_csv(fdir / "forecast_esval_all_h50_per_query.csv.gz")
pick = fe[fe.method == "r4_symctx_orglv [original]"].set_index("query_id").sort_index()
clim = fe[fe.method == "Climatology"].set_index("query_id").sort_index()
z = np.load(pdir / "param_predvol.npz", allow_pickle=True)
assert (z["query_id"] == pick.index.to_numpy()).all()
day = ep.loc[pick.index, "session_date"].astype(str).to_numpy()
print("queries", len(day), "days", len(np.unique(day)))
for cfg in ("fhs x predvol (flat)|N200", "fhs x predvol (flat)|N50"):
    for met in ("es", "es_fair"):
        d = z[f"{cfg}|{met}"].astype(np.float64) - pick[met].to_numpy()
        c = clim[met].mean()
        for seed in (650, 651, 652):
            m, lo, hi = paired_boot(d, n_boot=2000, seed=seed)
            _, clo, chi = paired_boot_cluster(d, day, n_boot=2000, seed=seed)
            print(f"{cfg} {met} seed {seed}: diff {-m / c:+.4f} iid [{-hi / c:+.4f}, {-lo / c:+.4f}] "
                  f"clustered [{-chi / c:+.4f}, {-clo / c:+.4f}]")
        # analytic check: per-day sums give the clustered variance; iid variance from queries
        g = pd.Series(d).groupby(day)
        s, n = g.sum().to_numpy(), g.size().to_numpy()
        G = len(s)
        mu = d.mean()
        v_cl = G / (G - 1) * np.sum((s - n * mu) ** 2) / n.sum() ** 2
        v_iid = d.var(ddof=1) / len(d)
        print(f"   se iid {np.sqrt(v_iid) / c:.5f}  se clustered {np.sqrt(v_cl) / c:.5f}  design effect {v_cl / v_iid:.2f}")
