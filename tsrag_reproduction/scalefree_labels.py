"""Scale- and time-free variant of the SI650 relevance labels (labels/<tag> -> labels/<tag>_scalefree).

The original distance is d = RMSE(y_q, y_c) between H-step future cumulative log-return paths,
which is dominated by how FAR each price moved: two quiet hours are close regardless of shape.
Here each future path is first put on a common time axis and a common size:
  1. time:  the path (with y(0) = 0 at the decision time) is linearly interpolated at
            N_POINTS evenly spaced fractions of the horizon, t = k/N_POINTS, k = 1..N_POINTS,
            so a move spread over 2 hours and the same move over 5 minutes give the same points
            (identity when H = N_POINTS, e.g. the 12-bar episodes);
  2. scale: the resampled path is divided by its own RMS,
            z = y / sqrt(mean_k y[k]^2),   d_sf = RMSE(z_q, z_c) = sqrt(2 - 2 cos(y_q, y_c)),
so d_sf in [0, 2] depends only on the paths' shape (0 = same shape, sqrt(2) = unrelated,
2 = mirror image), not on their size or duration.

Everything else is kept from the original labels so the two label sets differ only in the
distance: the SAME query/candidate pairs (same availability rule), grades from the same
train-query x train-candidate quantiles (label_config grade_quantiles), score = exp(-d/T) with
T = median train-train distance.

Run (CPU): python scalefree_labels.py <si650_root> [--processed-dir P --tag T]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_POINTS = 12

ap = argparse.ArgumentParser()
ap.add_argument("si650_root")
ap.add_argument("--processed-dir", help="default: <si650_root>/data/processed")
ap.add_argument("--tag", default="q12_h12", help="episode / label directory name")
cli = ap.parse_args()
si650 = Path(cli.si650_root).expanduser()
proc = Path(cli.processed_dir).expanduser() if cli.processed_dir else si650 / "data/processed"
src, dst = proc / "labels" / cli.tag, proc / "labels" / f"{cli.tag}_scalefree"
dst.mkdir(parents=True, exist_ok=True)

orig_cfg = json.loads((src / "label_config.json").read_text())
lcfg = orig_cfg["labels_config"]
labels = pd.read_parquet(src / "labels.parquet")
tgt = pd.read_parquet(proc / "episodes" / cli.tag / "targets.parquet")
y = tgt.filter(like="fut_cum_ret_h").to_numpy(float)
row_of = pd.Series(np.arange(len(tgt)), index=tgt.episode_id)

H = y.shape[1]
if H != N_POINTS:  # resample onto a common time axis, starting from y(0) = 0
    path = np.concatenate([np.zeros((len(y), 1)), y], axis=1)
    t_new = np.arange(1, N_POINTS + 1) * H / N_POINTS
    lo = np.floor(t_new).astype(int)
    hi = np.minimum(lo + 1, H)
    w = t_new - lo
    y = path[:, lo] * (1 - w) + path[:, hi] * w
rms = np.sqrt(np.mean(y ** 2, axis=1))
# a perfectly flat future (no price change over the whole horizon, common with 1-min bars) has no
# shape; it gets z = 0, so two flat futures are identical (d = 0) and flat vs moving is d = 1
flat = rms == 0
z = np.where(flat[:, None], 0.0, y / np.where(flat, 1.0, rms)[:, None])
q, c = row_of[labels.query_id].to_numpy(), row_of[labels.candidate_id].to_numpy()
dist = np.sqrt(np.mean((z[q] - z[c]) ** 2, axis=1))

train_pairs = ((labels.query_split == "train") & (labels.candidate_split == "train")).to_numpy()
thresholds = np.quantile(dist[train_pairs], lcfg["grade_quantiles"])
grade = np.zeros(len(dist), dtype=np.int8)
for g, thr in zip([3, 2, 1], thresholds):
    grade[(grade == 0) & (dist <= thr)] = g
temp = float(np.median(dist[train_pairs]))

out = labels[["query_id", "candidate_id", "query_split", "candidate_split"]].copy()
out["distance"] = dist.astype(np.float32)
out["grade"] = grade
out["score"] = np.exp(-dist / temp).astype(np.float32)
out.to_parquet(dst / "labels.parquet", index=False)

grade_counts = {s: {int(k): int(v) for k, v in out[out.query_split == s].grade.value_counts().sort_index().items()}
                for s in ["train", "val", "test"]}
(dst / "label_config.json").write_text(json.dumps({
    "definition": f"RMSE between future cumulative log-return paths after resampling each to {N_POINTS} "
                  "evenly spaced fractions of the horizon and dividing by its own RMS (= sqrt(2 - 2 cos)); "
                  "graded by train-only distance quantiles; score = exp(-d/T)",
    "derived_from": str(src), "horizon_bars": H, "resampled_points": N_POINTS, "labels_config": lcfg,
    "grade_thresholds": {"grade3_max_distance": float(thresholds[0]), "grade2_max_distance": float(thresholds[1]),
                         "grade1_max_distance": float(thresholds[2])},
    "temperature": temp, "n_pairs": int(len(out)), "n_flat_future_episodes": int(flat.sum()),
    "share_flat_in_labelled_pairs": float((flat[q] | flat[c]).mean()), "grade_counts_by_query_split": grade_counts,
    "availability_rule": orig_cfg.get("availability_rule"),
}, indent=2))
print("thresholds", thresholds.round(4), "T", round(temp, 4))
print("grade counts", grade_counts)
rank = lambda a: pd.Series(a).rank().to_numpy()
print("spearman(original d, scale-free d):", round(np.corrcoef(rank(labels.distance), rank(dist))[0, 1], 3))
