"""Round 8 (E33): the closed-form Random ES@k against Monte Carlo, with the Monte Carlo standard error.
2,000 draws (the planned check) and 50,000 draws, 20 val pool queries, both views. Val only.
python e33_mc_check.py <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

from setlevel import K, VIEWS, es_curve, load_base, pool_mats, rand_curve

out = Path(sys.argv[1])
d = load_base("val")
lab, Y, ls = d["lab"], d["Y"], d["ls"]
groups = list(lab.groupby("query_id", sort=False).indices.values())
rep = {}
for n_draw in (2000, 50000):
    rng = np.random.default_rng(33)
    rel, z = [], []
    for qi in range(20):
        ix = groups[qi]
        qr, cr = lab.qr[ix[0]], lab.cr.to_numpy()[ix]
        for view in VIEWS:
            X = Y[cr] if view == "raw" else Y[cr] * np.exp(ls[qr] - ls[cr])[:, None]
            D, dy = pool_mats(X, Y[qr])
            draws = np.array([es_curve(rng.choice(len(dy), K, replace=False), dy, D) for _ in range(n_draw)])
            cf = rand_curve(dy, D)
            mc = draws.mean(0)
            rel.append(np.abs(mc / cf - 1))
            z.append((mc - cf) / (draws.std(0, ddof=1) / np.sqrt(n_draw)))
    rel, z = np.array(rel), np.array(z)
    rep[n_draw] = {"max_rel_err": float(rel.max()), "mean_rel_err": float(rel.mean()),
                   "max_rel_err_by_k": rel.max(0).round(4).tolist(), "max_abs_z": float(np.abs(z).max()),
                   "share_abs_z_gt_1.96": float((np.abs(z) > 1.96).mean()), "mean_z": float(z.mean())}
    print(n_draw, rep[n_draw], flush=True)
(out / "mc_check.json").write_text(json.dumps(rep, indent=1))
