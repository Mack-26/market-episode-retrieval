"""Round 7: write phase2_frozen.json, the pre-registered phase-2 finalists, from E11-A tuning results only.

Every spread factor is read from the E25 / E27 / E29 summaries (tuned on E11-A); the E11-B numbers are copied
for the drift check. The tests and the claim wording are the round-7 plan's. Run once, before es_pool_val2 is opened.

python make_frozen.py <runs_root> <out_json> [--draft]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("out")
ap.add_argument("--draft", action="store_true", help="smoke test: allow overwriting, mark the file as a draft")
cli = ap.parse_args()
R = Path(cli.runs).expanduser()
out = Path(cli.out).expanduser()
assert cli.draft or not out.exists(), f"{out} exists: the frozen file is written once"

e25 = pd.read_csv(R / "round6/e25/e25_summary.csv").set_index("config")
e27 = pd.read_csv(R / "round6/e27/e27_summary.csv").set_index("config")
e27p = json.loads((R / "round6/e27/e27_pick.json").read_text())
e29 = pd.read_csv(R / "round7/e29/e29_summary.csv").set_index("config")
p0b = json.loads((R / "round7/e29/e29_p0b.json").read_text())
tun = json.loads((R / "round5/param/param_predvol_tuning.json").read_text())
bar = json.loads((R / "round6/e25/bar_law.json").read_text())


def b_of(row):
    return {"es all": float(row["es B"]), "es Q4": float(row["es B Q4"])}


def param(cfg, label, src=e25):
    r = src.loc[cfg]
    dist, rest = cfg.split(" x ")
    model, shape = rest.split(" (")
    return {"kind": "param", "label": label, "config": cfg, "dist": dist, "model": model, "shape": shape.rstrip(")"),
            "M": 1000, "rng": 760, "s": float(r.s), "s_h10": float(r.s_h10), "E11_B": b_of(r)}


def retr(x, N, beta, label):
    cfg = f"{x}|N{N}|b{beta:g}"
    r = e25.loc[cfg]
    return {"kind": "retr", "label": label, "config": cfg, "x": x, "N": N, "beta": beta, "s": float(r.s),
            "s_h10": float(r.s_h10), "E11_B": b_of(r)}


fin = {}
assert bar["es all"]["config"] == "mix0.2 x predvol (flat)" and bar["es all"]["s"] == 1.05
fin["P0"] = param("mix0.2 x predvol (flat)", "bar: mix0.2 x predvol (flat)")
if p0b["triggered"]:
    fin["P0b"] = param("mix0.2 x predvol_ol (flat)", "second bar: mix0.2 x predvol_ol (flat)", e29)
fin["P1"] = param("gauss x predvol (flat)", "gauss x predvol (flat)")
fin["P2"] = param("gauss x har (flat)", "gauss x har (flat)")
fin["P3_N200"] = retr("FHS", 200, 1.0, "FHS x predvol b1 N200")
fin["P3_N500"] = retr("FHS", 500, 1.0, "FHS x predvol b1 N500")
sel = e27p["selected"]
x, T, lam = sel.split("|")
r27 = e27.loc[sel]
assert x == "r4_symctx_orglv [original]" and T == "T2" and lam == "l0.5" and abs(e27p["s"] - 0.95) < 1e-9
fin["P4"] = {"kind": "hybrid", "label": "E27 hybrid: pick T2 lambda 0.5", "config": sel, "x": x, "T": 2.0,
             "lambda": 0.5, "s": float(e27p["s"]), "E11_B": b_of(r27),
             "gauss": {"dist": "mix0.2", "model": "predvol", "shape": "flat", "s": 1.05, "M": 500, "rng": 770}}
fin["P5"] = retr("r4_symctx_orglv [original]", 200, 1.0, "pick b1 N200")
fin["P6"] = retr("r5_lv_vf [original]", 200, 1.0, "r5_lv_vf b1 N200")
fin["P7"] = retr("r4_symctx_orglv [original]", 50, 0.0, "phase-1 product: pick raw N50 law (+ herded 10)")
r22 = e25.loc["E22frozen r3_symctx_slow [scalefree]"]
fin["P8"] = {"kind": "e22", "label": "frozen E22: r3_symctx_slow [scalefree] N200 b0.5 l0.5 k1.3",
             "x": "r3_symctx_slow [scalefree]", "c_g": float(tun["gauss x predvol (flat)"]["c"]), "kappa": 1.3,
             "s_law": float(r22.s), "s_h10": float(r22.s_h10), "E11_B": b_of(r22)}
for cfg in e29.index:
    dist, rest = cfg.split(" x ")
    model = rest.split(" (")[0]
    if model == "predvol":
        continue   # the same law as P0 / P1
    fin[f"P9 {dist} x {model}"] = param(cfg, f"E29 {cfg}", e29)

tests = [
    {"id": "T1", "type": "noninf", "a": "P4", "b": "P0", "subset": "all", "margin": -0.002,
     "text": "P4 - P0 plain ES skill, all queries, lower bound > -0.002"},
    {"id": "T2", "type": "noninf", "a": "P4", "b": "P0", "subset": "Q4", "margin": -0.003,
     "text": "P4 - P0 plain ES skill, Q4, lower bound > -0.003"},
    {"id": "T3", "type": "sup", "a": "P0", "b": "P7", "subset": "all", "margin": 0.0,
     "text": "P0 - P7 plain ES skill, all queries, lower bound > 0"},
    {"id": "T4", "type": "tost", "a": "P5", "b": "P3_N200", "subset": "all", "margin": 0.002,
     "text": "P5 - P3 (N200) plain ES skill, all queries, TOST with margin 0.002"},
]
if p0b["triggered"]:
    tests += [
        {"id": "T1b", "type": "noninf", "a": "P4", "b": "P0b", "subset": "all", "margin": -0.002,
         "text": "P4 - P0b plain ES skill, all, lower bound > -0.002"},
        {"id": "T2b", "type": "noninf", "a": "P4", "b": "P0b", "subset": "Q4", "margin": -0.003,
         "text": "P4 - P0b plain ES skill, Q4, lower bound > -0.003"}]
FZ = {
    "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    "draft": bool(cli.draft),
    "purpose": "phase-2 finalists, fixed by E11-A tuning only, before es_pool_val2 is opened (E31) and before the "
               "one phase-2 test run",
    "primary_bar": "P0",
    "runs_dirs": ["round3", "round4", "round5"],
    "volfc_dir": "round5/volfc",
    "extra_vol": "round7/e29/volfc_ol.parquet",
    "clim": {"size": 1000, "rng": 650},
    "bootstrap": {"type": "paired, clustered by session date", "n_boot": 10000, "rng": 9650},
    "holm_alpha": 0.05,
    "finalists": fin,
    "tests": tests,
    "monthly": ["P0", "P1"] + [k for k in fin if k.startswith("P9") and "predvol_ol" in k],
    "learned_rule": "learned rows = per-query mean of seeds 0/1/2; each seed must pass on its own at the same Holm level",
    "claims": {
        "T1+T2 pass": "a vol-rescaled retrieval law is as good as the best parametric law (within 0.002 / 0.003 "
                      "skill), not better",
        "T1 or T2 fail": "the vol-rescaled retrieval law is worse than the parametric law",
        "T3 pass": "the vol-scaled parametric bar beats the phase-1 retrieval product (pick raw N50 law)",
        "T4 pass": "retrieved futures are equivalent to random train futures once rescaled (within 0.002 skill)",
        "T4 fail": "equivalence to rescaled random train futures is not shown",
        "general": "no detectable information beyond a vol-scaled random-future law; differences are below about "
                   "0.0015 skill (the CI half-width)",
    },
    "p0b_rule": p0b,
    "no_retuning": "nothing in this file changes after es_pool_val2 (or test) is seen",
}
txt = json.dumps(FZ, indent=1, sort_keys=False)
out.write_text(txt)
print(txt)
print("sha256", hashlib.sha256(txt.encode()).hexdigest())
