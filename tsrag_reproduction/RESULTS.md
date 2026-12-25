# TS-RAG and episode retrieval — results and ablations (Manan)

**Contents**

| § | Topic | Status |
|---|---|---|
| 0 | Conventions (splits, metrics, CIs) | |
| 1 | TS-RAG reproduction on the paper's benchmarks | done (6/7; electricity not run) |
| 2 | Episode-ranking setup: episodes, pools, two label sets | done |
| 3 | A1 — main comparison: TS-RAG retriever vs baselines | done |
| 4 | A2 — relevance definition: original vs scale-free labels | done |
| 5 | A3 — query volatility (stratified results, Vol-match diagnostic) | done |
| 6 | A4 — TS-RAG input representation (price path vs returns) | done |
| 7 | A5 — single-feature screen (context features) | done |
| 8 | A6 — candidate pool: industry peers | done |
| 9 | A7 — candidate age | done |
| 10 | A8 — retrieval as a forecast | done |
| 11 | A9 — classic IR models: fusion, two-stage, PRF, MMR | done |
| 12 | A10 — bar size × window grid (full ablation suite per configuration) | done |
| 13 | A11 — mixed-duration pool (time invariance) | done |
| 14 | Secondary: TS-RAG as a forecaster on 512-bar stock series | done |
| 15 | Caveats and threats to validity | |
| 16 | Key findings in one place | |
| 17 | Files and how to reproduce | |

## 1. TS-RAG reproduction on the paper's benchmarks

| Dataset | MSE ours | MSE paper | MAE ours | MAE paper |
|---|---|---|---|---|
| ETTh1 | 0.3556 | 0.3557 | 0.3623 | 0.3624 |
| ETTh2 | 0.2451 | 0.2451 | 0.2981 | 0.2982 |
| ETTm1 | 0.2904 | 0.2906 | 0.3113 | 0.3114 |
| ETTm2 | 0.1465 | 0.1466 | 0.2230 | 0.2231 |
| Weather | 0.1453 | 0.1454 | 0.1770 | 0.1771 |
| Exchange Rate | 0.0624 | 0.0627 | 0.1716 | 0.1718 |
| Electricity | not run | 0.1120 | not run | 0.2002 |

## 2. Episode-ranking setup

**Two label sets, same pairs** (grades 3/2/1 = distance within the 5% / 15% / 35% train-train
quantiles):

| | Original (`q12_h12`) | Scale-free (`q12_h12_scalefree`) |
|---|---|---|
| distance | RMSE between the 12-step future cumulative log-return paths | the same RMSE after dividing each path by its own RMS size: d = √(2 − 2·cos) ∈ [0, 2] |
| what "relevant" means | the next hour moved a similar amount (and way) | the next hour had the same shape/direction, whatever its size |
| grade-3 / 2 / 1 cut-offs | 0.00126 / 0.00186 / 0.00290 | 0.417 / 0.644 / 1.076 |
| temperature (score = exp(−d/T)) | 0.00382 | 1.412 |
| val grade 3 / 2 / 1 / 0 | 36,200 / 61,075 / 110,976 / 291,749 | 23,642 / 49,622 / 100,768 / 325,968 |
| test grade 3 / 2 / 1 / 0 | 36,669 / 60,388 / 109,744 / 293,199 | 23,589 / 49,343 / 100,784 / 326,284 |

**Rankers**

| Ranker | Scores a candidate by |
|---|---|
| Random | random permutation |
| TS-RAG (price) | TS-RAG's retrieval rule (EOS-token embedding of `amazon/chronos-t5-base`, L2 distance) on the observed close path exp(cumsum(ret)); Chronos mean-scales, so this equals embedding raw closes |
| TS-RAG (ret) | the same rule on the 12 observed 5-min log returns |
| BM25 | each of the 5 train-scaled features (ret, log_range, log_volume, rvol, clv) cut into 8 equal-count bins (train edges); each bar gives one word per feature (`ret_7 log_range_2 …`), so an episode is a 60-word document; k1 = 1.2, b = 0.75, IDF and avgdl from train episodes |
| Vol-match (diagnostic) | closeness of observed realised volatility only: −\|log rv_q − log rv_c\|, rv = √Σ ret² over the 12 bars |

## 3. A1 — Main comparison: TS-RAG's retriever vs baselines (original labels)

**Test (2026), 1,000 queries**

| Method | nDCG@5 | nDCG@10 | nDCG@20 | Recall@10 | Recall@20 | nDCG@10 − Random [95% CI] |
|---|---|---|---|---|---|---|
| Random | 0.1688 | 0.1724 | 0.1790 | 0.0200 | 0.0398 | – |
| TS-RAG (price) | 0.1953 | 0.1993 | 0.2065 | 0.0216 | 0.0433 | +0.0269 [+0.0191, +0.0347] |
| TS-RAG (ret) | 0.1727 | 0.1741 | 0.1820 | 0.0184 | 0.0381 | +0.0017 [−0.0044, +0.0079] |
| **BM25** | **0.2148** | **0.2177** | 0.2215 | 0.0225 | 0.0465 | **+0.0453 [+0.0361, +0.0545]** |
| Vol-match | 0.2099 | 0.2174 | **0.2241** | **0.0239** | **0.0478** | +0.0450 [+0.0356, +0.0544] |

**Val (2025), 1,000 queries**

| Method | nDCG@5 | nDCG@10 | nDCG@20 | Recall@10 | Recall@20 | nDCG@10 − Random [95% CI] |
|---|---|---|---|---|---|---|
| Random | 0.1722 | 0.1761 | 0.1828 | 0.0199 | 0.0396 | – |
| TS-RAG (price) | 0.2035 | 0.2077 | 0.2144 | 0.0227 | 0.0458 | +0.0316 [+0.0238, +0.0394] |
| TS-RAG (ret) | 0.1709 | 0.1766 | 0.1836 | 0.0198 | 0.0418 | +0.0006 [−0.0056, +0.0067] |
| **BM25** | **0.2198** | **0.2193** | 0.2236 | 0.0225 | 0.0473 | **+0.0432 [+0.0344, +0.0521]** |
| Vol-match | 0.2124 | 0.2162 | **0.2250** | **0.0230** | **0.0485** | +0.0401 [+0.0312, +0.0490] |

Head-to-head, nDCG@10:

| | Val | Test |
|---|---|---|
| BM25 − TS-RAG (price) | +0.0116 [+0.0018, +0.0214] | +0.0184 [+0.0090, +0.0278] |
| Vol-match − BM25 | −0.0031 [−0.0117, +0.0054] | −0.0003 [−0.0086, +0.0080] |

## 4. A2 — Relevance definition: original vs scale-free labels

**Test, nDCG@10 − Random [95% CI]**

| Method | Original | Scale-free |
|---|---|---|
| TS-RAG (price) | +0.0269 [+0.0191, +0.0347] | −0.0020 [−0.0076, +0.0037] |
| TS-RAG (ret) | +0.0017 [−0.0044, +0.0079] | −0.0007 [−0.0065, +0.0052] |
| BM25 | +0.0453 [+0.0361, +0.0545] | **+0.0082 [+0.0022, +0.0142]** |
| Vol-match | +0.0450 [+0.0356, +0.0544] | +0.0001 [−0.0059, +0.0062] |

## 5. A3 — Query volatility: stratified results and the Vol-match diagnostic

**Original labels, test, nDCG@10**

| Query volatility | Queries | Grade-3 / ≥ 2 per query | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| Q1 (calmest) | 261 | 69.6 / 152.5 | 0.2459 | 0.3439 | 0.2488 | 0.4166 | **0.4259** |
| Q2 | 257 | 42.4 / 116.6 | 0.1901 | 0.2042 | 0.1968 | **0.2324** | 0.2265 |
| Q3 | 233 | 24.6 / 80.2 | 0.1462 | 0.1496 | 0.1463 | 0.1256 | 0.1305 |
| Q4 (most volatile) | 249 | 7.6 / 34.6 | **0.0959** | 0.0802 | 0.0925 | 0.0684 | 0.0584 |

**Original labels, val, nDCG@10**

| Query volatility | Queries | Grade-3 / ≥ 2 per query | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| Q1 (calmest) | 273 | 65.3 / 147.1 | 0.2368 | 0.3355 | 0.2392 | 0.3863 | **0.3960** |
| Q2 | 259 | 45.6 / 121.5 | 0.1971 | 0.2109 | 0.1990 | **0.2410** | 0.2242 |
| Q3 | 240 | 22.3 / 78.5 | 0.1459 | **0.1472** | 0.1441 | 0.1312 | 0.1184 |
| Q4 (most volatile) | 228 | 5.3 / 29.8 | **0.1002** | 0.0980 | 0.0990 | 0.0637 | 0.0721 |

**Scale-free labels, test, nDCG@10**

| Query volatility | Queries | Grade-3 / ≥ 2 per query | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| Q1 (calmest) | 261 | 22.0 / 70.0 | 0.1538 | 0.1486 | 0.1496 | **0.1581** | 0.1565 |
| Q2 | 257 | 22.0 / 69.9 | 0.1503 | 0.1495 | 0.1466 | **0.1581** | 0.1510 |
| Q3 | 233 | 26.6 / 77.9 | 0.1560 | 0.1584 | 0.1617 | **0.1635** | 0.1546 |
| Q4 (most volatile) | 249 | 24.2 / 74.4 | 0.1512 | 0.1472 | 0.1513 | **0.1644** | 0.1494 |

**Scale-free labels, val, nDCG@10**

| Query volatility | Queries | Grade-3 / ≥ 2 per query | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| Q1 (calmest) | 273 | 23.4 / 74.4 | 0.1557 | 0.1625 | 0.1569 | **0.1637** | 0.1451 |
| Q2 | 259 | 23.4 / 73.5 | 0.1520 | 0.1495 | 0.1558 | **0.1595** | 0.1358 |
| Q3 | 240 | 25.6 / 77.0 | 0.1566 | 0.1553 | 0.1563 | **0.1578** | 0.1454 |
| Q4 (most volatile) | 228 | 22.1 / 67.7 | 0.1495 | 0.1399 | 0.1444 | 0.1475 | **0.1603** |

## 6. A4 — TS-RAG input representation: price path vs returns

Same encoder, same distance; only the univariate series given to Chronos changes.

| nDCG@10 − Random (test) | Original | Scale-free |
|---|---|---|
| TS-RAG (price) | +0.0269 [+0.0191, +0.0347] | −0.0020 [−0.0076, +0.0037] |
| TS-RAG (ret) | +0.0017 [−0.0044, +0.0079] | −0.0007 [−0.0065, +0.0052] |

## 7. A5 — Single-feature screen (context features), val only

**Original labels (val), sorted**

| Ranker | nDCG@10 | vs Random [95% CI] | vs Random, most volatile quartile |
|---|---|---|---|
| rv_since_open | 0.2223 | +0.0457 [+0.0362, +0.0552] | −0.0303 [−0.0420, −0.0186] |
| BM25 (reference) | 0.2193 | +0.0427 [+0.0338, +0.0516] | −0.0377 [−0.0487, −0.0267] |
| win_rv | 0.2162 | +0.0396 [+0.0306, +0.0486] | −0.0294 [−0.0427, −0.0160] |
| rv_prev_day | 0.2091 | +0.0325 [+0.0236, +0.0415] | −0.0159 [−0.0302, −0.0016] |
| rv_prev_5d | 0.2088 | +0.0322 [+0.0232, +0.0412] | −0.0255 [−0.0379, −0.0131] |
| TS-RAG (price) (reference) | 0.2079 | +0.0313 [+0.0234, +0.0392] | −0.0024 [−0.0139, +0.0090] |
| spy_rv | 0.2017 | +0.0251 [+0.0181, +0.0321] | −0.0029 [−0.0146, +0.0088] |
| win_ret | 0.1991 | +0.0225 [+0.0156, +0.0294] | −0.0073 [−0.0199, +0.0054] |
| rel_ret | 0.1972 | +0.0206 [+0.0128, +0.0284] | −0.0067 [−0.0204, +0.0070] |
| mom_15m | 0.1942 | +0.0176 [+0.0105, +0.0247] | −0.0110 [−0.0221, +0.0001] |
| gap | 0.1892 | +0.0126 [+0.0057, +0.0195] | −0.0078 [−0.0195, +0.0039] |
| spy_ret | 0.1880 | +0.0114 [+0.0051, +0.0177] | −0.0023 [−0.0131, +0.0085] |
| ret_since_open | 0.1863 | +0.0097 [+0.0032, +0.0161] | −0.0065 [−0.0181, +0.0051] |
| sector_ret | 0.1838 | +0.0072 [+0.0008, +0.0136] | −0.0036 [−0.0137, +0.0065] |
| vol_abn | 0.1802 | +0.0036 [−0.0031, +0.0103] | −0.0032 [−0.0148, +0.0083] |
| min_to_close | 0.1757 | −0.0009 [−0.0074, +0.0057] | −0.0041 [−0.0149, +0.0067] |
| tod_min | 0.1755 | −0.0011 [−0.0077, +0.0055] | −0.0041 [−0.0149, +0.0067] |
| ac1 | 0.1750 | −0.0016 [−0.0078, +0.0045] | −0.0060 [−0.0146, +0.0027] |
| trend | 0.1742 | −0.0024 [−0.0084, +0.0035] | +0.0047 [−0.0066, +0.0160] |
| pos_in_range | 0.1706 | −0.0059 [−0.0117, −0.0001] | +0.0008 [−0.0092, +0.0107] |

**Scale-free labels (val), sorted**

| Ranker | nDCG@10 | vs Random [95% CI] | vs Random, most volatile quartile |
|---|---|---|---|
| win_ret | 0.1593 | +0.0058 [−0.0003, +0.0119] | +0.0134 [−0.0006, +0.0274] |
| rel_ret | 0.1587 | +0.0051 [−0.0009, +0.0111] | +0.0050 [−0.0077, +0.0176] |
| BM25 (reference) | 0.1575 | +0.0039 [−0.0022, +0.0101] | −0.0020 [−0.0154, +0.0113] |
| rv_prev_5d | 0.1562 | +0.0027 [−0.0035, +0.0088] | +0.0001 [−0.0120, +0.0123] |
| mom_15m | 0.1554 | +0.0018 [−0.0041, +0.0077] | −0.0158 [−0.0270, −0.0047] |
| gap | 0.1542 | +0.0007 [−0.0052, +0.0065] | +0.0074 [−0.0047, +0.0195] |
| ac1 | 0.1541 | +0.0006 [−0.0053, +0.0064] | −0.0062 [−0.0182, +0.0059] |
| vol_abn | 0.1537 | +0.0001 [−0.0056, +0.0059] | +0.0002 [−0.0123, +0.0127] |
| sector_ret | 0.1536 | −0.0000 [−0.0058, +0.0058] | −0.0043 [−0.0157, +0.0071] |
| trend | 0.1535 | −0.0000 [−0.0059, +0.0058] | +0.0019 [−0.0094, +0.0132] |
| ret_since_open | 0.1528 | −0.0007 [−0.0065, +0.0051] | +0.0031 [−0.0093, +0.0154] |
| pos_in_range | 0.1528 | −0.0008 [−0.0066, +0.0050] | +0.0024 [−0.0098, +0.0146] |
| TS-RAG (price) (reference) | 0.1522 | −0.0013 [−0.0071, +0.0045] | −0.0096 [−0.0223, +0.0031] |
| spy_rv | 0.1519 | −0.0017 [−0.0075, +0.0042] | +0.0039 [−0.0088, +0.0166] |
| spy_ret | 0.1518 | −0.0017 [−0.0076, +0.0042] | +0.0029 [−0.0093, +0.0152] |
| rv_prev_day | 0.1509 | −0.0026 [−0.0084, +0.0032] | −0.0062 [−0.0191, +0.0068] |
| tod_min | 0.1503 | −0.0033 [−0.0092, +0.0026] | −0.0027 [−0.0156, +0.0101] |
| min_to_close | 0.1498 | −0.0038 [−0.0097, +0.0021] | −0.0026 [−0.0155, +0.0104] |
| rv_since_open | 0.1482 | −0.0053 [−0.0111, +0.0004] | −0.0065 [−0.0189, +0.0059] |
| win_rv | 0.1463 | −0.0073 [−0.0131, −0.0015] | +0.0108 [−0.0032, +0.0249] |

## 8. A6 — Candidate pool composition: industry peers

**Historical candidates (existing pools), val + test queries — share relevant (grade ≥ 2)**

| Candidate | Share of pool | Original | Scale-free |
|---|---|---|---|
| Other sector | 79.4% | 19.9% | 14.7% |
| Same sector, other ticker | 15.3% | 15.7% | 14.5% |
| Same ticker, earlier session | 5.3% | 22.8% | 14.5% |

**Same-time peers** (same-sector ticker, same observation window as the query; 5,408 pairs;
1,838 of 2,000 val + test queries have one):

| | Original | Scale-free |
|---|---|---|
| P(grade ≥ 2) | 32.5% | 38.6% |
| P(grade 3) | 18.7% | 22.9% |

## 9. A7 — Candidate age

**Relevance by candidate age**

| Age | Val share of pool | Val P(≥2) orig. | Val P(≥2) scale-free | Test share of pool | Test P(≥2) orig. | Test P(≥2) scale-free |
|---|---|---|---|---|---|---|
| < 3 months | 7.4% | 0.2045 | 0.1473 | 5.9% | 0.1921 | 0.1450 |
| 3–12 months | 22.7% | 0.2088 | 0.1450 | 17.9% | 0.2080 | 0.1454 |
| 1–2 years | 30.2% | 0.2274 | 0.1469 | 23.6% | 0.2039 | 0.1444 |
| > 2 years | 39.7% | **0.1596** | 0.1470 | 52.7% | 0.1852 | 0.1468 |

**nDCG@10 within an age bucket — original labels**

| Age | Split | Queries | Random | Recency | TS-RAG (price) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| < 3 months | val | 895 | 0.3263 | 0.3268 | 0.3457 | 0.3689 | 0.3722 |
| 3–12 months | val | 1000 | 0.3284 | 0.3219 | 0.3573 | 0.3732 | 0.3677 |
| 1–2 years | val | 1000 | 0.3426 | 0.3450 | 0.3601 | 0.3619 | 0.3714 |
| > 2 years | val | 1000 | 0.2928 | **0.3632** | 0.3166 | 0.3570 | 0.3692 |
| < 3 months | test | 472 | 0.3113 | 0.3251 | 0.3239 | 0.3674 | 0.3708 |
| 3–12 months | test | 1000 | 0.3172 | 0.3099 | 0.3425 | 0.3642 | 0.3594 |
| 1–2 years | test | 1000 | 0.3217 | 0.3045 | 0.3505 | 0.3616 | 0.3792 |
| > 2 years | test | 1000 | 0.3068 | **0.3670** | 0.3334 | 0.3563 | 0.3609 |

**nDCG@10 within an age bucket — scale-free labels**

| Age | Split | Queries | Random | Recency | TS-RAG (price) | BM25 | Vol-match |
|---|---|---|---|---|---|---|---|
| < 3 months | val | 895 | 0.2913 | 0.2873 | 0.2881 | 0.2981 | 0.2901 |
| 3–12 months | val | 1000 | 0.2923 | 0.2951 | 0.2942 | 0.2984 | 0.2926 |
| 1–2 years | val | 1000 | 0.2934 | 0.2991 | 0.2970 | 0.2925 | 0.2896 |
| > 2 years | val | 1000 | 0.2911 | 0.3004 | 0.2804 | 0.3053 | 0.2994 |
| < 3 months | test | 472 | 0.2951 | 0.3069 | 0.2927 | 0.2996 | 0.3003 |
| 3–12 months | test | 1000 | 0.2941 | 0.2892 | 0.3013 | 0.3038 | 0.2910 |
| 1–2 years | test | 1000 | 0.2913 | 0.2918 | 0.2983 | 0.2953 | 0.2987 |
| > 2 years | test | 1000 | 0.2907 | 0.2917 | 0.2896 | 0.2874 | 0.2833 |

## 10. A8 — Retrieval as a forecast

**Val (1,000 queries)**

| Top-10 forecast | MSE skill | IC | Hit rate | Vol IC |
|---|---|---|---|---|
| Random, mean | −0.0957 | −0.0023 | 0.4967 | −0.0037 |
| TS-RAG (price), mean | −0.0733 | 0.0143 | 0.5060 | 0.4262 |
| BM25, mean | −0.1048 | 0.0105 | 0.5140 | 0.7248 |
| Vol-match, mean | −0.0874 | 0.0032 | 0.5110 | 0.7410 |
| Random, vol-scaled | −0.1612 | 0.0102 | 0.5020 | 0.7504 |
| TS-RAG (price), vol-scaled | −0.2790 | 0.0217 | 0.5140 | 0.7448 |
| BM25, vol-scaled | −0.1416 | 0.0184 | 0.5170 | 0.7539 |
| Vol-match, vol-scaled | −0.0740 | 0.0066 | 0.5090 | 0.7415 |
| *Oracle (original), mean* | *0.8182* | *0.9715* | *0.9330* | *0.8221* |
| *Oracle (scale-free), mean* | *0.4508* | *0.9086* | *0.9350* | *0.0127* |
| *Oracle (original), vol-scaled* | *0.3369* | *0.9437* | *0.9330* | *0.8033* |
| *Oracle (scale-free), vol-scaled* | *0.4809* | *0.9378* | *0.9340* | *0.7527* |

**Test (1,000 queries)**

| Top-10 forecast | MSE skill | IC | Hit rate | Vol IC |
|---|---|---|---|---|
| Random, mean | −0.1235 | −0.0045 | 0.4973 | −0.0029 |
| TS-RAG (price), mean | −0.1032 | −0.0597 | 0.4740 | 0.4193 |
| BM25, mean | −0.1308 | 0.0042 | 0.5140 | 0.7118 |
| Vol-match, mean | −0.1192 | −0.0202 | 0.4770 | 0.7246 |
| Random, vol-scaled | −0.1826 | −0.0021 | 0.4952 | 0.7349 |
| TS-RAG (price), vol-scaled | −0.1436 | −0.0300 | 0.4850 | 0.7340 |
| BM25, vol-scaled | −0.1705 | 0.0082 | 0.5150 | 0.7290 |
| Vol-match, vol-scaled | −0.1106 | −0.0189 | 0.4780 | 0.7249 |
| *Oracle (original), mean* | *0.8859* | *0.9714* | *0.9320* | *0.8208* |
| *Oracle (scale-free), mean* | *0.4807* | *0.9173* | *0.9360* | *0.0298* |
| *Oracle (original), vol-scaled* | *0.1779* | *0.9410* | *0.9230* | *0.7876* |
| *Oracle (scale-free), vol-scaled* | *0.2418* | *0.9376* | *0.9380* | *0.7414* |

## 11. A9 — Classic IR retrieval models

**Original labels**

| Method | Val nDCG@10 | Val vs BM25 [95% CI] | Test nDCG@10 | Test vs BM25 [95% CI] | Test distinct tickers | Test future spread |
|---|---|---|---|---|---|---|
| Random | 0.1759 | −0.0434 [−0.0523, −0.0344] | 0.1743 | −0.0434 [−0.0525, −0.0342] | 7.93 | 1.3137 |
| TS-RAG (price) | 0.2078 | −0.0116 [−0.0213, −0.0018] | 0.1985 | −0.0192 [−0.0285, −0.0098] | 7.84 | 1.3128 |
| **BM25** | 0.2193 | – | **0.2177** | – | 7.23 | 1.3137 |
| RRF (BM25 + TS-RAG) | 0.2167 | −0.0026 [−0.0101, +0.0048] | 0.2094 | −0.0083 [−0.0154, −0.0012] | 7.49 | 1.3135 |
| RRF (BM25 + TS-RAG + Vol) | **0.2214** | +0.0021 [−0.0052, +0.0095] | 0.2173 | −0.0004 [−0.0075, +0.0067] | 7.36 | 1.3108 |
| BM25 → TS-RAG (top 100) | 0.2180 | −0.0013 [−0.0100, +0.0074] | 0.2096 | −0.0081 [−0.0164, +0.0001] | 7.50 | 1.3134 |
| BM25 + Rocchio PRF | 0.2160 | −0.0033 [−0.0064, −0.0002] | 0.2147 | −0.0030 [−0.0057, −0.0004] | 7.26 | 1.3166 |
| BM25 + MMR (λ 0.7) | 0.2196 | +0.0003 [−0.0018, +0.0024] | 0.2147 | −0.0030 [−0.0052, −0.0008] | 7.25 | 1.3164 |

**Scale-free labels**

| Method | Val nDCG@10 | Val vs BM25 [95% CI] | Test nDCG@10 | Test vs BM25 [95% CI] |
|---|---|---|---|---|
| Random | 0.1527 | −0.0048 [−0.0110, +0.0014] | 0.1532 | −0.0077 [−0.0138, −0.0016] |
| TS-RAG (price) | 0.1520 | −0.0055 [−0.0137, +0.0027] | 0.1514 | −0.0095 [−0.0178, −0.0012] |
| **BM25** | 0.1575 | – | 0.1609 | – |
| RRF (BM25 + TS-RAG) | 0.1532 | −0.0043 [−0.0114, +0.0027] | 0.1512 | −0.0097 [−0.0164, −0.0030] |
| RRF (BM25 + TS-RAG + Vol) | 0.1539 | −0.0036 [−0.0105, +0.0032] | 0.1541 | −0.0068 [−0.0137, +0.0001] |
| BM25 → TS-RAG (top 100) | 0.1538 | −0.0037 [−0.0119, +0.0045] | 0.1512 | −0.0097 [−0.0177, −0.0017] |
| BM25 + Rocchio PRF | **0.1579** | +0.0003 [−0.0025, +0.0032] | 0.1590 | −0.0020 [−0.0049, +0.0010] |
| BM25 + MMR (λ 0.7) | 0.1572 | −0.0003 [−0.0023, +0.0018] | **0.1615** | +0.0005 [−0.0016, +0.0026] |

## 12. A10 — Bar size × window grid

| config | bar | window | episodes | coverage | flat futures | orig. grade-3 Q1 / Q4 | scale-free grade-3 Q1 / Q4 |
|---|---|---|---|---|---|---|---|
| b1m_q5 | 1 min | 5 min | 6,587,522 | 79.3% | 0.0% | 60.8 / 6.7 | 24.7 / 23.4 |
| b1m_q15 | 1 min | 15 min | 4,482,712 | 57.0% | 0.0% | 74.9 / 3.6 | 23.0 / 27.3 |
| b1m_q30 | 1 min | 30 min | 2,633,921 | 36.5% | 0.0% | 74.0 / 3.9 | 22.6 / 21.0 |
| b1m_q60 | 1 min | 60 min | 938,335 | 15.9% | 0.0% | 72.4 / 4.9 | 25.0 / 27.1 |
| b5m_q3 | 5 min | 15 min | 1,560,557 | 98.0% | 0.0% | 52.7 / 9.8 | 26.2 / 26.2 |
| b5m_q6 | 5 min | 30 min | 1,405,110 | 96.2% | 0.0% | 59.7 / 6.8 | 23.8 / 26.7 |
| b5m_q12 | 5 min | 60 min | 1,109,454 | 92.6% | 0.0% | 65.3 / 5.3 | 23.4 / 22.1 |
| b5m_q24 | 5 min | 120 min | 578,049 | 85.9% | 0.0% | 66.5 / 8.0 | 29.3 / 24.5 |
| b15m_q4 | 15 min | 60 min | 413,391 | 99.9% | 0.0% | 53.9 / 11.5 | 24.3 / 22.4 |
| b15m_q8 | 15 min | 120 min | 238,616 | 99.9% | 0.0% | 59.5 / 8.0 | 26.8 / 23.1 |

| config | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match | BM25 on Q4 | best IR model vs BM25 | top single feature | # features sig. |
|---|---|---|---|---|---|---|---|---|---|
| b1m_q5 | 0.1583 | +0.0252* | +0.0050 | +0.0482* | +0.0530* | -0.0314* | RRF (BM25 + TS-RAG + Vol) +0.0025 | win_rv +0.0523 | 13 |
| b1m_q15 | 0.1769 | +0.0511* | +0.0078* | +0.0632* | +0.0740* | -0.0368* | RRF (BM25 + TS-RAG + Vol) +0.0171* | win_rv +0.0742 | 14 |
| b1m_q30 | 0.1821 | +0.0498* | +0.0205* | +0.0531* | +0.0735* | -0.0337* | RRF (BM25 + TS-RAG + Vol) +0.0184* | win_rv +0.0747 | 13 |
| b1m_q60 | 0.1810 | +0.0370* | +0.0279* | +0.0329* | +0.0747* | -0.0196* | RRF (BM25 + TS-RAG + Vol) +0.0344* | win_rv +0.0750 | 13 |
| b5m_q3 | 0.1526 | +0.0198* | +0.0041 | +0.0472* | +0.0400* | -0.0210* | BM25 + Rocchio PRF +0.0014 | rv_since_open +0.0456 | 15 |
| b5m_q6 | 0.1628 | +0.0264* | -0.0021 | +0.0494* | +0.0485* | -0.0225* | RRF (BM25 + TS-RAG + Vol) +0.0021 | win_rv +0.0484 | 12 |
| b5m_q12 | 0.1761 | +0.0316* | +0.0006 | +0.0432* | +0.0401* | -0.0364* | RRF (BM25 + TS-RAG + Vol) +0.0021 | rv_since_open +0.0457 | 12 |
| b5m_q24 | 0.1706 | +0.0300* | +0.0090* | +0.0404* | +0.0382* | -0.0260* | BM25 + MMR (lambda 0.7) -0.0005 | win_rv +0.0377 | 12 |
| b15m_q4 | 0.1572 | +0.0139* | -0.0051 | +0.0342* | +0.0345* | -0.0292* | RRF (BM25 + TS-RAG + Vol) -0.0004 | rv_since_open +0.0353 | 11 |
| b15m_q8 | 0.1674 | +0.0226* | -0.0062* | +0.0396* | +0.0277* | -0.0207* | BM25 + Rocchio PRF +0.0013 | rv_since_open +0.0327 | 14 |

**Scale-free labels, val**

| config | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match | BM25 on Q4 | best IR model vs BM25 | top single feature | # features sig. |
|---|---|---|---|---|---|---|---|---|---|
| b1m_q5 | 0.1418 | -0.0017 | +0.0004 | +0.0009 | +0.0058* | -0.0052 | BM25 + MMR (lambda 0.7) +0.0028* | spy_rv +0.0068 | 3 |
| b1m_q15 | 0.1550 | +0.0053 | -0.0026 | +0.0008 | +0.0033 | -0.0001 | RRF (BM25 + TS-RAG + Vol) +0.0051 | win_ret +0.0062 | 2 |
| b1m_q30 | 0.1494 | +0.0012 | +0.0046 | +0.0050 | +0.0053 | +0.0094 | RRF (BM25 + TS-RAG + Vol) +0.0008 | win_ret +0.0054 | 0 |
| b1m_q60 | 0.1603 | +0.0004 | +0.0044 | -0.0030 | +0.0009 | -0.0085 | RRF (BM25 + TS-RAG + Vol) +0.0094* | spy_rv +0.0063 | 1 |
| b5m_q3 | 0.1303 | -0.0006 | +0.0028 | +0.0028 | -0.0045 | +0.0074 | BM25 -> TS-RAG (top 100) +0.0003 | trend +0.0038 | 0 |
| b5m_q6 | 0.1437 | +0.0025 | -0.0024 | +0.0051 | -0.0001 | +0.0025 | RRF (BM25 + TS-RAG) +0.0027 | ret_since_open +0.0094 | 1 |
| b5m_q12 | 0.1536 | -0.0013 | +0.0000 | +0.0039 | -0.0073* | -0.0020 | BM25 + Rocchio PRF +0.0003 | win_ret +0.0058 | 0 |
| b5m_q24 | 0.1566 | +0.0043 | +0.0016 | +0.0015 | -0.0011 | -0.0010 | BM25 + MMR (lambda 0.7) +0.0010 | pos_in_range +0.0066 | 1 |
| b15m_q4 | 0.1299 | -0.0011 | +0.0000 | -0.0016 | +0.0021 | -0.0079 | RRF (BM25 + TS-RAG) +0.0036 | trend +0.0062 | 2 |
| b15m_q8 | 0.1467 | -0.0017 | -0.0021 | +0.0024 | -0.0012 | -0.0002 | BM25 + Rocchio PRF +0.0001 | tod_min +0.0046 | 0 |

**Original labels, test**

| config | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match | BM25 on Q4 | best IR model vs BM25 | top single feature | # features sig. |
|---|---|---|---|---|---|---|---|---|---|
| b1m_q5 | 0.1608 | +0.0275* | +0.0050 | +0.0442* | +0.0471* | -0.0336* | RRF (BM25 + TS-RAG + Vol) +0.0027 | win_rv +0.0523 | 13 |
| b1m_q15 | 0.1816 | +0.0466* | +0.0107* | +0.0519* | +0.0604* | -0.0208* | RRF (BM25 + TS-RAG + Vol) +0.0102* | win_rv +0.0742 | 14 |
| b1m_q30 | 0.1841 | +0.0441* | +0.0178* | +0.0425* | +0.0704* | -0.0370* | RRF (BM25 + TS-RAG + Vol) +0.0255* | win_rv +0.0747 | 13 |
| b1m_q60 | 0.1897 | +0.0343* | +0.0208* | +0.0182* | +0.0656* | -0.0242* | RRF (BM25 + TS-RAG + Vol) +0.0371* | win_rv +0.0750 | 13 |
| b5m_q3 | 0.1522 | +0.0174* | -0.0026 | +0.0403* | +0.0387* | -0.0256* | RRF (BM25 + TS-RAG + Vol) +0.0026 | rv_since_open +0.0456 | 15 |
| b5m_q6 | 0.1630 | +0.0269* | +0.0023 | +0.0382* | +0.0418* | -0.0325* | RRF (BM25 + TS-RAG + Vol) +0.0053 | win_rv +0.0484 | 12 |
| b5m_q12 | 0.1724 | +0.0269* | +0.0017 | +0.0453* | +0.0450* | -0.0275* | RRF (BM25 + TS-RAG + Vol) -0.0004 | rv_since_open +0.0457 | 12 |
| b5m_q24 | 0.1740 | +0.0257* | +0.0025 | +0.0305* | +0.0363* | -0.0256* | RRF (BM25 + TS-RAG + Vol) +0.0079* | win_rv +0.0377 | 12 |
| b15m_q4 | 0.1600 | +0.0213* | +0.0032 | +0.0357* | +0.0312* | -0.0248* | BM25 + Rocchio PRF +0.0017 | rv_since_open +0.0353 | 11 |
| b15m_q8 | 0.1720 | +0.0211* | -0.0003 | +0.0302* | +0.0275* | -0.0290* | RRF (BM25 + TS-RAG + Vol) +0.0008 | rv_since_open +0.0327 | 14 |

**Scale-free labels, test**

| config | Random | TS-RAG (price) | TS-RAG (ret) | BM25 | Vol-match | BM25 on Q4 | best IR model vs BM25 | top single feature | # features sig. |
|---|---|---|---|---|---|---|---|---|---|
| b1m_q5 | 0.1428 | +0.0015 | +0.0094* | +0.0025 | +0.0007 | +0.0056 | BM25 + Rocchio PRF +0.0010 | spy_rv +0.0068 | 3 |
| b1m_q15 | 0.1519 | +0.0026 | -0.0004 | -0.0016 | -0.0020 | +0.0136* | RRF (BM25 + TS-RAG + Vol) +0.0029 | win_ret +0.0062 | 2 |
| b1m_q30 | 0.1502 | +0.0064* | +0.0067* | -0.0010 | +0.0031 | -0.0035 | RRF (BM25 + TS-RAG + Vol) +0.0070* | win_ret +0.0054 | 0 |
| b1m_q60 | 0.1626 | -0.0002 | +0.0061* | -0.0015 | -0.0033 | -0.0094 | BM25 -> TS-RAG (top 100) +0.0046 | spy_rv +0.0063 | 1 |
| b5m_q3 | 0.1293 | -0.0035 | -0.0019 | +0.0003 | -0.0009 | +0.0015 | BM25 + MMR (lambda 0.7) +0.0014 | trend +0.0038 | 0 |
| b5m_q6 | 0.1441 | +0.0002 | +0.0020 | -0.0009 | -0.0017 | +0.0061 | BM25 -> TS-RAG (top 100) +0.0034 | ret_since_open +0.0094 | 1 |
| b5m_q12 | 0.1527 | -0.0020 | -0.0007 | +0.0082* | +0.0001 | +0.0133* | BM25 + MMR (lambda 0.7) +0.0005 | win_ret +0.0058 | 0 |
| b5m_q24 | 0.1563 | -0.0062* | -0.0040 | -0.0009 | -0.0006 | -0.0026 | BM25 -> TS-RAG (top 100) +0.0023 | pos_in_range +0.0066 | 1 |
| b15m_q4 | 0.1303 | -0.0016 | +0.0026 | +0.0033 | +0.0016 | +0.0023 | BM25 + MMR (lambda 0.7) +0.0017 | trend +0.0062 | 2 |
| b15m_q8 | 0.1490 | +0.0021 | +0.0062* | -0.0018 | +0.0055 | +0.0009 | RRF (BM25 + TS-RAG) +0.0033 | tod_min +0.0046 | 0 |

**Retrieval as a forecast, val** (top 10, plain average; vol IC = Spearman of forecast vs actual
future volatility)

| config | hit rate best real / Random / scale-free oracle | vol IC BM25 / Random vol-scaled | best MSE skill |
|---|---|---|---|
| b1m_q5 | 0.532 / 0.496 / 0.940 | 0.707 / 0.684 | -0.0512 |
| b1m_q15 | 0.518 / 0.493 / 0.944 | 0.829 / 0.841 | -0.0660 |
| b1m_q30 | 0.536 / 0.497 / 0.950 | 0.839 / 0.876 | -0.0339 |
| b1m_q60 | 0.511 / 0.495 / 0.938 | 0.787 / 0.874 | -0.0457 |
| b5m_q3 | 0.506 / 0.501 / 0.973 | 0.645 / 0.594 | -0.0553 |
| b5m_q6 | 0.520 / 0.509 / 0.940 | 0.689 / 0.679 | -0.0352 |
| b5m_q12 | 0.514 / 0.497 / 0.935 | 0.725 / 0.750 | -0.0733 |
| b5m_q24 | 0.499 / 0.502 / 0.940 | 0.698 / 0.744 | -0.0680 |
| b15m_q4 | 0.517 / 0.491 / 0.957 | 0.636 / 0.578 | -0.1006 |
| b15m_q8 | 0.524 / 0.492 / 0.933 | 0.601 / 0.613 | -0.0653 |

**Retrieval as a forecast, test**

| config | hit rate best real / Random / scale-free oracle | vol IC BM25 / Random vol-scaled | best MSE skill |
|---|---|---|---|
| b1m_q5 | 0.534 / 0.494 / 0.961 | 0.699 / 0.667 | -0.0642 |
| b1m_q15 | 0.492 / 0.497 / 0.933 | 0.804 / 0.818 | -0.0853 |
| b1m_q30 | 0.501 / 0.493 / 0.962 | 0.815 / 0.847 | -0.0880 |
| b1m_q60 | 0.518 / 0.506 / 0.947 | 0.722 / 0.836 | -0.0610 |
| b5m_q3 | 0.496 / 0.489 / 0.967 | 0.609 / 0.545 | -0.0609 |
| b5m_q6 | 0.495 / 0.498 / 0.955 | 0.716 / 0.703 | -0.1024 |
| b5m_q12 | 0.514 / 0.497 / 0.936 | 0.712 / 0.735 | -0.1032 |
| b5m_q24 | 0.489 / 0.508 / 0.935 | 0.674 / 0.724 | -0.0877 |
| b15m_q4 | 0.504 / 0.507 / 0.955 | 0.571 / 0.542 | -0.0699 |
| b15m_q8 | 0.519 / 0.500 / 0.946 | 0.621 / 0.620 | -0.0910 |

**Candidate age by configuration (val)**

| config | orig. P(≥2) < 3 mo | orig. P(≥2) > 2 yr | scale-free P(≥2) < 3 mo | scale-free P(≥2) > 2 yr | Recency − Random within > 2 yr (orig.) |
|---|---|---|---|---|---|
| b1m_q5 | 0.191 | 0.152 | 0.154 | 0.154 | +0.046 |
| b1m_q15 | 0.210 | 0.164 | 0.151 | 0.151 | +0.067 |
| b1m_q30 | 0.220 | 0.168 | 0.144 | 0.143 | +0.046 |
| b1m_q60 | 0.225 | 0.168 | 0.150 | 0.150 | +0.051 |
| b5m_q3 | 0.186 | 0.152 | 0.153 | 0.152 | +0.040 |
| b5m_q6 | 0.194 | 0.154 | 0.154 | 0.156 | +0.047 |
| b5m_q12 | 0.205 | 0.160 | 0.147 | 0.147 | +0.070 |
| b5m_q24 | 0.205 | 0.155 | 0.153 | 0.156 | +0.072 |
| b15m_q4 | 0.189 | 0.157 | 0.139 | 0.145 | +0.055 |
| b15m_q8 | 0.195 | 0.155 | 0.151 | 0.150 | +0.063 |

## 13. A11 — Mixed-duration pool (time invariance)

**Share of candidates relevant (grade ≥ 2), test — rows = query duration, columns = candidate
duration**

| Query \ candidate | 15 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|
| 15 min | 0.212 | 0.178 | 0.159 | 0.161 |
| 30 min | 0.200 | 0.171 | 0.153 | 0.151 |
| 60 min | 0.164 | 0.140 | 0.127 | 0.123 |
| 120 min | 0.161 | 0.137 | 0.124 | 0.124 |

**Rankers, nDCG@10 − Random [95% CI]; share of the top 10 with the query's own duration (test)**

| Ranker | Val | Test | Same duration in top 10 |
|---|---|---|---|
| Same-duration (diagnostic) | +0.0064 [−0.0000, +0.0127] | +0.0010 [−0.0051, +0.0070] | 100% |
| TS-RAG (price), native length | +0.0029 [−0.0034, +0.0093] | +0.0032 [−0.0028, +0.0092] | 92% |
| TS-RAG (price), resampled to 12 pts | +0.0017 [−0.0043, +0.0076] | +0.0020 [−0.0041, +0.0080] | 33% |
| Vol-match | +0.0004 [−0.0054, +0.0062] | +0.0037 [−0.0022, +0.0095] | 26% |
| BM25 | **−0.0142 [−0.0197, −0.0086]** | **−0.0130 [−0.0185, −0.0075]** | 26% |

## 14. Secondary: TS-RAG as a forecaster on 512-bar stock series

| Model | MSE@64 | MAE@64 | MSE@12 | MAE@12 |
|---|---|---|---|---|
| TS-RAG | 0.0261 | 0.0873 | 0.0052 | 0.0341 |
| Chronos-Bolt (no retrieval) | 0.0265 | 0.0880 | 0.0051 | 0.0338 |
| Last value | **0.0238** | **0.0821** | **0.0048** | **0.0317** |

## 17. Files and how to reproduce

Figures are in `figures/` (one per ablation, PNG for viewing and PDF for LaTeX); every figure
is drawn from these files by `make_figures.py`.

| Path | Contents |
|---|---|
| `ranking/per_query_{original,scalefree}.csv` | §3–§6: one row per query × method (nDCG@5/10/20, Recall@5/10/20, volatility quartile, relevant counts) |
| `ranking/ranking_summary.json` | summary of the same |
| `ranking/feature_screen_{original,scalefree}.csv` | §7 |
| `ranking/label_config_scalefree.json` | scale-free label thresholds and counts |
| `extras/candidate_age_{relevance,ranking}.csv` | §9 |
| `extras/retrieval_forecast.csv` | §10 |
| `extras/retrieval_models_per_query_{original,scalefree}.csv` | §11 |
| `agg/<config>/` | §12, one folder per configuration: the same files as `ranking/` and `extras/`, plus episode, label and bar summaries |
| `agg/grid_summary.csv` | §12, one row per configuration × split |
| `mixed/per_query_mixed.csv`, `mixed/mixed_summary.json` | §13 |
| `results_stocks.json`, `stocks.patch` | §14 |

**Code** (this folder; runs on Great Lakes, account `si650f26_class`)

| Step | Command |
|---|---|
| Benchmark reproduction (§1) | `sbatch --export=ALL,DATASET=ETTh1 run_zeroshot.sbatch` (any dataset; `EVAL=1` adds baselines) — clean copy in `tsrag-reproduction/` |
| Scale-free labels (§2) | `python scalefree_labels.py ~/SI650_intraday_retrieval` |
| TS-RAG scores (§3) | `sbatch run_episode_retrieval.sbatch` (GPU, ~7 min) |
| BM25 scores (§3) | `sbatch run_bm25.sbatch` (CPU, < 1 min) |
| All ranking metrics (§3–§6) | `sbatch run_evaluate.sbatch` (CPU, < 1 min) |
| Context features + screen (§7) | `sbatch run_screen.sbatch` (CPU, ~1 min) |
| Candidate age, forecast, IR models (§9–§11) | `sbatch run_extras.sbatch` (CPU, ~3 min) |
| Aggregation grid, full suite per configuration (§12) | `sbatch --export=ALL,BAR=1,Q=5 run_agg_config.sbatch` per configuration (GPU, 6–40 min) |
| Grid tables (§12) | `python summarize_grid.py` (local) |
| Mixed-duration pool (§13) | `sbatch --export=ALL,BAR=5,QS="3 6 12 24" run_mixed_pool.sbatch` (GPU, ~20 min) |
| Stock forecasting (§14) | `sbatch run_stocks.sbatch` (GPU, ~7 h; ~30 min from cache) |
| Tables in this file | `python summarize_results.py` (local) |
| Figures (`figures/`, PNG + PDF) | `python make_figures.py` (local) |
