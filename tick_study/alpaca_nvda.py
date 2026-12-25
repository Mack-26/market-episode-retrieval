"""Download NVDA quotes from Alpaca and keep 1-second top-of-book bars for the regular session.

For each trading day the script pages through /v2/stocks/NVDA/quotes (09:30-16:00 New York) and, for every
second, keeps the last quote seen: bid/ask price and size. It then forward-fills seconds with no update and
saves one parquet per day. Raw quotes are never written to disk.

Columns of <out>/NVDA_<YYYY-MM-DD>.parquet (23,400 rows, one per second):
  ts (UTC), bid, ask, bid_size, ask_size, mid, n_quotes (quote updates within that second; 0 = forward-filled)

Keys: ~/.config/alpaca/keys with lines APCA_API_KEY_ID=... and APCA_API_SECRET_KEY=... (never printed).
usage: python alpaca_nvda.py <out_dir> [--days 20] [--end 2026-12-16] [--feed sip|iex] [--symbol NVDA]
"""
import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--days", type=int, default=20)
ap.add_argument("--end", default=str(date.today() - timedelta(days=1)))
ap.add_argument("--feed", default="sip")
ap.add_argument("--symbol", default="NVDA")
cli = ap.parse_args()
out = Path(cli.out).expanduser()
out.mkdir(parents=True, exist_ok=True)

keys = dict(l.strip().split("=", 1) for l in open(Path("~/.config/alpaca/keys").expanduser()) if "=" in l)
H = {"APCA-API-KEY-ID": keys["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": keys["APCA_API_SECRET_KEY"]}
NY = ZoneInfo("America/New_York")
s = requests.Session()
s.headers.update(H)


def get(url, params):
    for attempt in range(8):
        r = s.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            raise SystemExit(f"HTTP {r.status_code} from {url}: {r.text[:300]}")
        return r.json()
    raise SystemExit(f"gave up on {url}")


# trading calendar (full and half days); keep the last --days full regular sessions up to --end
end = date.fromisoformat(cli.end)
cal = get("https://paper-api.alpaca.markets/v2/calendar",
          {"start": str(end - timedelta(days=60)), "end": str(end)})
days = [c for c in cal if c["open"] == "09:30" and c["close"] == "16:00"][-cli.days:]
print(f"{len(days)} full sessions: {days[0]['date']} .. {days[-1]['date']}, feed={cli.feed}", flush=True)

for c in days:
    f = out / f"{cli.symbol}_{c['date']}.parquet"
    if f.exists():
        continue
    d = date.fromisoformat(c["date"])
    t0 = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY)
    t1 = datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY)
    params = {"start": t0.isoformat(), "end": t1.isoformat(), "limit": 10000, "feed": cli.feed, "sort": "asc"}
    per_sec, n_raw, tic = [], 0, time.time()
    while True:
        js = get(f"https://data.alpaca.markets/v2/stocks/{cli.symbol}/quotes", params)
        q = js.get("quotes") or []
        if q:
            df = pd.DataFrame(q)[["t", "bp", "ap", "bs", "as"]]
            df["t"] = pd.to_datetime(df.t, utc=True, format="ISO8601").dt.floor("s")
            df = df[(df.bp > 0) & (df.ap > 0) & (df.ap >= df.bp)]
            g = df.groupby("t")
            per_sec.append(g.last().assign(n=g.size()))
            n_raw += len(q)
        if not js.get("next_page_token"):
            break
        params["page_token"] = js["next_page_token"]
    if not per_sec:
        print(f"{c['date']}: no quotes", flush=True)
        continue
    x = pd.concat(per_sec)
    x = x.groupby(level=0).agg(bp=("bp", "last"), ap=("ap", "last"), bs=("bs", "last"), as_=("as", "last"),
                               n=("n", "sum"))
    grid = pd.date_range(t0.astimezone(ZoneInfo("UTC")), periods=23400, freq="s")
    x = x.reindex(grid)
    x["n"] = x.n.fillna(0).astype(np.int32)
    x[["bp", "ap", "bs", "as_"]] = x[["bp", "ap", "bs", "as_"]].ffill().bfill()
    res = pd.DataFrame({"ts": grid, "bid": x.bp.to_numpy(), "ask": x.ap.to_numpy(),
                        "bid_size": x.bs.to_numpy(), "ask_size": x.as_.to_numpy(),
                        "mid": (x.bp.to_numpy() + x.ap.to_numpy()) / 2, "n_quotes": x.n.to_numpy()})
    res.to_parquet(f, index=False)
    print(f"{c['date']}: {n_raw:,} quotes -> {len(res)} s, {(res.n_quotes > 0).mean():.1%} seconds with an update, "
          f"median spread {np.median(res.ask - res.bid):.4f}, {time.time() - tic:.0f}s", flush=True)
