"""Round 6 (E28): r6_std_law against r5_std (and FHS) at the same N and beta under the law protocol, from the E25
per-query arrays (each config at its own A-tuned s, seeds averaged per query; per-seed differences too).

python e28_ci.py <si650_root> <pool_processed_dir> <volfc_dir> <e25_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_common import E11, clim_scores  # noqa: E402
from retrieval_metrics import paired_boot, paired_boot_cluster  # noqa: E402

si650, pool, volfc, d = sys.argv[1:5]
d = Path(d).expanduser()
E = E11(si650, pool, volfc)
clim = dict(zip(("es", "crps"), clim_scores(E)))
A, B, q4 = E.isA, ~E.isA, E.q4


def load(x):
    z = np.load(d / f"law_retr_{x.replace(' ', '_').replace('[', '').replace(']', '')}.npz", allow_pickle=True)
    return z


rows = []
za, zb, zf = load("r6_std_law [original]"), load("r5_std [original]"), load("FHS")
for N in (50, 200):
    for beta in ("0", "1"):
        def get(z, x, seeds):
            arr = {met: np.stack([z[f"{x}|s{s}|N{N}|b{beta}|{met}"] for s in seeds]) for met in ("es", "crps")}
            j = int(np.argmin(arr["es"].mean(0)[:, A].mean(1)))
            return {met: v[:, j] for met, v in arr.items()}
        a = get(za, "r6_std_law [original]", (0, 1, 2))
        for ref_name, ref in (("r5_std", get(zb, "r5_std [original]", (0, 1, 2))), ("FHS", get(zf, "FHS", (0,)))):
            for met in ("es", "crps"):
                for sub, msk in (("B", B), ("B Q4", B & q4)):
                    rm = ref[met].mean(0)
                    dd = (rm - a[met].mean(0))[msk] / clim[met][msk].mean()
                    m_, lo, hi = paired_boot(dd, 2000)
                    _, clo, chi = paired_boot_cluster(dd, E.day[msk], 2000)
                    ps = [float((rm - a[met][s])[msk].mean() / clim[met][msk].mean()) for s in range(3)]
                    rows.append({"N": N, "beta": beta, "vs": ref_name, "metric": met, "subset": sub, "diff": m_,
                                 "lo": lo, "hi": hi, "cl_lo": clo, "cl_hi": chi, "seeds": np.round(ps, 4).tolist()})
df = pd.DataFrame(rows)
df.to_csv(d / "e28_ci.csv", index=False)
print(df.round(4).to_string())
