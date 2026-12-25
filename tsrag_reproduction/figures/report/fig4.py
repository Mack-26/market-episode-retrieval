# fig 4: per-ticker test MSE@64 for TS-RAG and chronos-bolt, divided by the last-value MSE so 1.0 is the baseline.
# usage: python fig4.py <results json from eval_compare.py> <out.png>
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); m = d["models"]; out = sys.argv[2]
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
lv = m["Last value"]["per_var_mse@64"]
tick = sorted(lv, key=lambda t: m["TS-RAG"]["per_var_mse@64"][t] / lv[t])
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
x = range(len(tick)); w = 0.38
r_ts = [m["TS-RAG"]["per_var_mse@64"][t] / lv[t] for t in tick]
r_cb = [m["Chronos-Bolt"]["per_var_mse@64"][t] / lv[t] for t in tick]
ax.vlines(list(x), [min(a,b) for a,b in zip(r_cb,r_ts)], [max(a,b) for a,b in zip(r_cb,r_ts)], color="#ddd", lw=2, zorder=1)
ax.scatter(list(x), r_cb, s=34, color="#9e9e9e", label="Chronos-Bolt (no retrieval)", zorder=2)
ax.scatter(list(x), r_ts, s=34, color="#08519c", label="TS-RAG (Chronos-Bolt + retrieval)", zorder=3)
ax.axhline(1, color="#c0392b", lw=1.2); ax.text(-0.4, 1.006, "Last value = 1.00 (lower is better)", color="#c0392b", ha="left", va="bottom", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(tick, rotation=60, fontsize=8.5)
ax.set_ylim(0.98, max(r_cb + r_ts) * 1.02); ax.grid(axis="y", color="#eee", lw=0.6)
ax.set_ylabel("Test MSE@64 relative to last value")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.savefig(out)
print("worse than last value:", sum(r > 1 for r in r_ts), sum(r > 1 for r in r_cb), "TS-RAG<CB:", sum(a < b for a, b in zip(r_ts, r_cb)), "range", round(min(r_ts),3), round(max(r_ts),3))
for k in ("TS-RAG","Chronos-Bolt","Last value"): print(k, {kk: round(v,4) for kk,v in m[k].items() if not kk.startswith("per_var")})
