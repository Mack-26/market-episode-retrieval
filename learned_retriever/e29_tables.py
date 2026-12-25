"""Round 7 (E29): tables and CIs for the classical vol models and predvol_ol as path laws on E11.

Same protocol as e25_tables.py: each law gets one spread factor s tuned on E11-A by plain ES over all A queries (the
herded-10 product its own s), and is reported on E11-B. Skill against Clim-1000. CIs vs the primary bar (mix0.2 x
predvol (flat), s 1.05, the E25 'es all' cell, read from the E25 npz): d = (bar - method) / mean Clim-1000 score,
positive = the method is better, paired over B queries, 2,000 resamples, iid and clustered by session date.
Pre-registered rule: mix0.2 x predvol_ol (flat) becomes the second bar P0b if its B ES all difference has a
clustered CI > 0.

python e29_tables.py <si650_root> <pool_processed_dir> <volfc_dir> <e25_dir> <e29_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, S_GRID, bar_perquery, clim_scores  # noqa: E402
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

si650, pool, volfc, e25, d = sys.argv[1:6]
d, e25 = Path(d).expanduser(), Path(e25).expanduser()
E = E11(si650, pool, volfc)
clim = dict(zip(("es", "crps"), clim_scores(E)))
A, B, q4 = E.isA, ~E.isA, E.q4
SUBS = {"A": A, "A Q4": A & q4, "B": B, "B Q4": B & q4}
sk = lambda v, met, m: 1 - v[m].mean() / clim[met][m].mean()

cfgs = {}
for f in sorted(d.glob("law_param_*.npz")):
    z = np.load(f, allow_pickle=True)
    assert (z["query_id"] == E.qids).all()
    for key in z.files:
        if "|" in key:
            c, met = key.rsplit("|", 1)
            cfgs.setdefault(c, {})[met] = z[key].astype(np.float64)

bar = bar_perquery(e25, "es all")
barc = bar_perquery(e25, "crps all")
assert bar["config"] == "mix0.2 x predvol (flat)" and abs(bar["s"] - 1.05) < 1e-9
# the rerun of the bar law inside E29 uses the same draws, so it must match E25 exactly
jb = int(np.argmin(np.abs(S_GRID - 1.05)))
rep = float(np.max(np.abs(cfgs["mix0.2 x predvol (flat)"]["es"][jb] - bar["es"])))
print(f"bar law rerun vs E25: max |diff| per query {rep:.3e}", flush=True)

rows, cis = [], []
for c, v in cfgs.items():
    j = int(np.argmin(v["es"][:, A].mean(1)))
    jh = int(np.argmin(v["es_h10"][:, A].mean(1)))
    dist, rest = c.split(" x ")
    r = {"config": c, "dist": dist, "vol_model": rest.split(" (")[0], "s": float(S_GRID[j]), "s_h10": float(S_GRID[jh])}
    for sub, m in SUBS.items():
        r[f"es {sub}"] = sk(v["es"][j], "es", m)
        r[f"crps {sub}"] = sk(v["crps"][j], "crps", m)
    for sub in ("B", "B Q4"):
        m = SUBS[sub]
        r[f"cov80 {sub}"] = float(v["cov80"][j][m].mean())
        r[f"lrr {sub}"] = float(v["lrr"][j][m].mean())
        r[f"es_h10 {sub}"] = sk(v["es_h10"][jh], "es", m)
    rows.append(r)
    for met, ref in (("es", bar["es"]), ("crps", barc["crps"])):
        for sub in ("B", "B Q4"):
            m = SUBS[sub]
            dd = (ref - v[met][j])[m] / clim[met][m].mean()
            mu, lo, hi = paired_boot(dd, 2000)
            _, clo, chi = paired_boot_cluster(dd, E.day[m], 2000)
            cis.append({"config": c, "s": float(S_GRID[j]), "metric": met, "subset": sub, "diff_vs_bar": mu,
                        "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi})
df = pd.DataFrame(rows).sort_values(["dist", "es B"], ascending=[True, False])
df.to_csv(d / "e29_summary.csv", index=False)
ci = pd.DataFrame(cis)
ci.to_csv(d / "e29_ci.csv", index=False)
r0 = ci[(ci.config == "mix0.2 x predvol_ol (flat)") & (ci.metric == "es") & (ci.subset == "B")].iloc[0]
p0b = bool(r0.diff_vs_bar > 0 and r0.cl_lo > 0)
(d / "e29_p0b.json").write_text(json.dumps({"rule": "mix0.2 x predvol_ol (flat) beats the bar on E11-B plain ES all "
                                            "with a clustered CI > 0", "diff": r0.diff_vs_bar, "cl_lo": r0.cl_lo,
                                            "cl_hi": r0.cl_hi, "triggered": p0b, "bar_rerun_max_diff": rep}, indent=1))
pd.set_option("display.width", 250)
print(df.to_string(index=False), flush=True)
print(ci.to_string(index=False), flush=True)
print("P0b triggered:", p0b)
