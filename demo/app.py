"""Demo: retrieve past market episodes whose next hour looked like this one's.

Pick a 2026 test query (one stock, one observed hour of 5-minute bars). Each method ranks the query's pool of
500 earlier episodes; the app shows the top 10, what happened after each of them, and how relevant they were
(grades come from how close each candidate's next hour was to the query's actual next hour).

Run:  streamlit run app.py      (data in data/, not in git: rebuild it with demo/rebuild_data.sh)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
GRADE_COLORS = {0: "#c9c9c9", 1: "#f2b134", 2: "#2a9d8f", 3: "#1d3557"}
BP = 1e4  # paths are cumulative log returns; show them in basis points


@st.cache_resource
def load():
    z = np.load(DATA / "demo_data.npz")
    meta = json.loads((DATA / "demo_meta.json").read_text())
    d = {k: z[k] for k in z.files}
    return d, meta


def ndcg10(grades):
    gain = (2.0 ** grades - 1) / np.log2(np.arange(2, grades.shape[-1] + 2))
    return gain.sum(-1)


@st.cache_data
def all_scores(label_set, mode):
    d, meta = load()
    g = d[f"grade_{label_set}"].astype(np.float64)
    ideal = ndcg10(-np.sort(-g, axis=1)[:, :10])
    rows = {}
    for i, m in enumerate(meta["methods"]):
        top = d[f"{mode}__{i}"]
        s = ndcg10(np.take_along_axis(g, top.astype(np.int64), axis=1))
        rows[m] = np.where(ideal > 0, s / np.where(ideal > 0, ideal, 1), np.nan)
    rng = np.random.default_rng(650)
    rand = [ndcg10(np.take_along_axis(g, rng.permuted(np.tile(np.arange(500), (1000, 1)), axis=1)[:, :10], axis=1))
            for _ in range(20)]
    rows["Random"] = np.nanmean(np.where(ideal > 0, np.array(rand) / np.where(ideal > 0, ideal, 1), np.nan), axis=0)
    return pd.DataFrame(rows), ideal


d, meta = load()
methods = meta["methods"]
qep = d["query_ep"]
obs, fut = d["obs_path"], d["fut_path"]
rv = np.sqrt((np.diff(np.concatenate([np.zeros((len(obs), 1)), obs], axis=1), axis=1) ** 2).sum(1))
q_rv = rv[qep]
edges = np.quantile(q_rv, [0.25, 0.5, 0.75])
q_quart = np.searchsorted(edges, q_rv)

st.set_page_config(page_title="Market episode retrieval", layout="wide")
st.title("Market episode retrieval")
st.caption("Query: one stock's last hour of 5-minute bars. Documents: earlier hours whose next hour is already "
           "known. A good result is a past hour whose next hour moved like the query's next hour did.")

with st.sidebar:
    st.header("Query")
    tickers = sorted({meta["ticker"][e] for e in qep})
    tick = st.selectbox("Stock", ["All"] + tickers)
    vol = st.selectbox("How volatile was the observed hour", ["All", "Calmest quarter", "Q2", "Q3",
                                                              "Most volatile quarter"])
    keep = np.ones(len(qep), bool)
    if tick != "All":
        keep &= np.array([meta["ticker"][e] == tick for e in qep])
    if vol != "All":
        keep &= q_quart == ["Calmest quarter", "Q2", "Q3", "Most volatile quarter"].index(vol)
    choices = np.flatnonzero(keep)
    label = {i: f"{meta['ticker'][qep[i]]}  {meta['obs_end'][qep[i]][:16]}" for i in choices}
    qi = st.selectbox(f"Query ({len(choices)} match)", choices, format_func=label.get)
    st.header("Ranking")
    m1 = st.selectbox("Method A", methods, index=0)
    m2 = st.selectbox("Method B", methods, index=methods.index("Euclidean (ret)"))
    mode = st.radio("Top 10", ["herd50", "plain"],
                    format_func={"herd50": "Diverse: 10 picked from the top 50 (as delivered)",
                                 "plain": "Plain: the 10 highest scores"}.get)
    label_set = st.radio("Relevance labels", ["original", "scalefree"],
                         format_func={"original": "Same next-hour path (size and shape)",
                                      "scalefree": "Same next-hour shape only"}.get)

tab1, tab2 = st.tabs(["One query", "All 1,000 test queries"])

with tab1:
    e_q = qep[qi]
    pool = d["pool_ep"][qi]
    grades = d[f"grade_{label_set}"][qi]
    ideal = ndcg10(np.sort(grades)[::-1][:10].astype(float))
    st.subheader(f"{meta['ticker'][e_q]}, hour ending {meta['obs_end'][e_q][:16]}")
    st.write(f"Pool: 500 earlier episodes, {(grades >= 2).sum()} of them relevant (grade 2 or 3). "
             f"Next hour: {fut[e_q][-1] * BP:+.0f} bp.")
    cols = st.columns(2)
    for col, m in zip(cols, (m1, m2)):
        top = d[f"{mode}__{methods.index(m)}"][qi].astype(int)
        g = grades[top].astype(float)
        score = ndcg10(g) / ideal if ideal > 0 else float("nan")
        with col:
            st.markdown(f"**{m}**: nDCG@10 = {score:.3f}, {(g >= 2).sum()} of 10 relevant")
            fig, ax = plt.subplots(figsize=(6, 3.6))
            x_obs, x_fut = np.arange(-11, 1), np.arange(1, 13)
            for j in top[::-1]:
                e = pool[j]
                c = GRADE_COLORS[int(grades[j])]
                ax.plot(x_obs, (obs[e] - obs[e][-1]) * BP, color=c, lw=0.8, alpha=0.6)
                ax.plot(np.r_[0, x_fut], np.r_[0, fut[e]] * BP, color=c, lw=1.2)
            ax.plot(x_obs, (obs[e_q] - obs[e_q][-1]) * BP, color="black", lw=2.2, label="query, observed")
            ax.plot(np.r_[0, x_fut], np.r_[0, fut[e_q]] * BP, color="crimson", lw=2.2, ls="--",
                    label="query, what happened")
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlabel("5-minute bars from now")
            ax.set_ylabel("cumulative return (bp)")
            ax.legend(fontsize=7, loc="upper left")
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(pd.DataFrame({
                "rank": np.arange(1, 11),
                "stock": [meta["ticker"][pool[j]] for j in top],
                "hour ending": [meta["obs_end"][pool[j]][:16] for j in top],
                "next hour (bp)": [round(float(fut[pool[j]][-1] * BP)) for j in top],
                "grade": grades[top],
            }), hide_index=True, width="stretch")
    st.caption("Grades: 3 dark blue, 2 teal, 1 amber, 0 grey. Grade thresholds come from training-period "
               "distances between next-hour paths.")

with tab2:
    df, ideal_all = all_scores(label_set, mode)
    ok = ideal_all > 0
    q4 = q_quart == 3
    out = pd.DataFrame({"nDCG@10, all": df[ok].mean(), "nDCG@10, most volatile quarter": df[ok & q4].mean()})
    st.dataframe(out.sort_values("nDCG@10, all", ascending=False).style.format("{:.3f}"),
                 width="stretch")
    st.caption("Ties broken by pool order, Random averaged over 20 shuffles here; the report's tables use a "
               "fixed random tie-break and 50 shuffles, so the last digit can differ. "
               "'Flat future first' ignores the query: it shows what the size-and-shape labels reward.")
