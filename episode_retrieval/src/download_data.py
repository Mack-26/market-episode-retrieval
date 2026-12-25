"""Stage 1: download 1-minute OHLCV files from the HF Data Library REST API.

Documented mechanism (https://hfdatalibrary.com/pages/api):
  GET {api_base}/symbols/{ticker}               public; listing + file metadata
  GET {api_base}/bars/{ticker}?version=clean    API key (header X-API-Key); full 1-minute history, Parquet
Rate limits: 100 data downloads/min, 300 requests/min; 429 responses carry Retry-After.

Behaviour:
  * Files already registered in `existing_files` (e.g. the AAPL browser export) are only
    registered (size, sha256, row count, date range), never re-downloaded or modified.
  * Downloads go to `<file>.part` and are atomically renamed after verification, so an
    interrupted run resumes by re-requesting only missing tickers. Files are made read-only.
  * Existing raw files are skipped unless --force; nothing is downloaded twice.
  * No other provider is ever substituted. Tickers the source cannot serve are recorded in
    data/metadata/failed_tickers.csv with the reason.
  * The API key is read from $HFDATALIBRARY_API_KEY or ~/.config/hfdatalibrary/api_key and is
    never logged or written to metadata.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import stat
import time
from pathlib import Path

import pandas as pd
import requests

from .common import (RAW_COLUMNS, cfg_path, load_config, raw_path_for, read_json, repo_path,
                     setup_logging, sha256_file, write_json)

log = setup_logging("download")

SOURCE_LIMITATIONS = [
    "Single venue: bars are built from IEX Exchange HIST (TOPS trade reports) only. Volume is "
    "observed IEX volume (~2-3% of consolidated US volume), not consolidated-tape volume, and "
    "OHLC can differ from the consolidated tape.",
    "Regular hours only (09:30-16:00 ET); early-close days end at 13:00 ET.",
    "Provider 'clean' version drops zero-volume minutes, OHLC violations, duplicates, "
    "|log return|>25% bars and Brownlees-Gallo (3xMAD) outliers, so missing minutes usually "
    "mean no IEX trade (or a provider-filtered bar), not a feed outage.",
    "Prices and volumes are split-adjusted only (no dividend adjustment) as of the 2026-10-06 "
    "provider basis change.",
    "IEX trade-break (bust) messages are not applied; busted trades may remain in bars.",
    "Provider known issue: the 2024-12-23 session is truncated at 10:22 ET (incomplete IEX HIST record).",
    "Ticker universe is not point-in-time (survivorship); META is not listed (legacy FB symbol only).",
]


class ApiError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(message)
        self.status = status


def get_api_key(cfg: dict) -> str:
    env = cfg["source"].get("api_key_env", "HFDATALIBRARY_API_KEY")
    if os.environ.get(env):
        return os.environ[env].strip()
    key_file = repo_path(cfg["source"]["api_key_file"])
    if key_file.exists():
        key = key_file.read_text().strip()
        if key:
            return key
    raise RuntimeError(
        f"No HF Data Library API key. Register (free) at https://hfdatalibrary.com/pages/download, "
        f"then `export {env}=...` or save it to {key_file} (chmod 600).")


class Client:
    def __init__(self, cfg: dict, api_key: str | None):
        s = cfg["source"]
        self.base = s["api_base"].rstrip("/")
        self.min_interval = float(s["min_request_interval_sec"])
        self.max_retries = int(s["max_retries"])
        self.backoff = float(s["backoff_base_sec"])
        self.timeout = float(s["timeout_sec"])
        self.session = requests.Session()
        self.api_key = api_key
        self._last = 0.0

    def _throttle(self):
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def get(self, path: str, params: dict | None = None, auth: bool = False, stream: bool = False):
        headers = {"X-API-Key": self.api_key} if auth else {}
        url = f"{self.base}{path}"
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=self.timeout, stream=stream)
            except requests.RequestException as e:
                if attempt == self.max_retries:
                    raise ApiError(None, f"network error after {attempt + 1} attempts: {e}") from e
                delay = self.backoff * 2 ** attempt
                log.warning("GET %s network error (%s); retry in %.0fs", path, type(e).__name__, delay)
                time.sleep(delay)
                continue
            if r.status_code == 200:
                return r
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_retries:
                    raise ApiError(r.status_code, f"HTTP {r.status_code} after {attempt + 1} attempts")
                retry_after = r.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff * 2 ** attempt
                log.warning("GET %s -> HTTP %s; retry in %.0fs", path, r.status_code, delay)
                time.sleep(delay)
                continue
            # 400/401/403/404: not retryable.
            detail = r.text[:200].replace("\n", " ")
            hints = {401: "missing/invalid API key (keys expire every 30 days)",
                     403: "email unverified or profile incomplete on hfdatalibrary.com",
                     404: "ticker/version not available on the source"}
            raise ApiError(r.status_code, f"HTTP {r.status_code}: {hints.get(r.status_code, detail)}")
        raise ApiError(None, "unreachable")


def describe_file(path: Path) -> dict:
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    ts = pd.to_datetime(df["datetime"])
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "first_ts": str(ts.min()),
        "last_ts": str(ts.max()),
        "source_values": sorted(map(str, df["source"].unique())),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def make_read_only(path: Path) -> None:
    path.chmod(stat.S_IRUSR | stat.S_IRGRP)


def download_ticker(client: Client, cfg: dict, ticker: str, dest: Path) -> dict:
    version = cfg["source"]["version"]
    meta = client.get(f"/symbols/{ticker}").json()
    if version not in meta.get("versions", {}):
        raise ApiError(404, f"version '{version}' not listed for {ticker}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = client.get(f"/bars/{ticker}", params={"version": version}, auth=True, stream=True)
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    info = describe_file(tmp)  # raises if unreadable / wrong schema
    if info["source_values"] != ["iex"]:
        tmp.unlink()
        raise ValueError(f"unexpected source values {info['source_values']} (expected only 'iex')")
    tmp.replace(dest)
    make_read_only(dest)
    return {"provider_last_modified": meta["versions"][version].get("last_modified"),
            "provider_size_bytes": meta["versions"][version].get("size_bytes"), **info}


def verify_existing_against_api(client: Client, cfg: dict, ticker: str) -> dict:
    """Download the API Parquet for an existing-file ticker to a verification dir and compare."""
    vdir = cfg_path(cfg, "verification_dir")
    vdir.mkdir(parents=True, exist_ok=True)
    dest = vdir / f"{ticker}_{cfg['source']['version']}_1min_api.parquet"
    if not dest.exists():
        download_ticker(client, cfg, ticker, dest)
    a = pd.read_csv(raw_path_for(cfg, ticker))
    b = pd.read_parquet(dest)
    a["datetime"] = pd.to_datetime(a["datetime"])
    b["datetime"] = pd.to_datetime(b["datetime"])
    end = min(a["datetime"].max(), b["datetime"].max())
    a, b = a[a["datetime"] <= end], b[b["datetime"] <= end]
    m = a.merge(b, on="datetime", how="outer", suffixes=("_csv", "_api"), indicator=True)
    both = m[m["_merge"] == "both"]
    diffs = {c: int((~((both[f"{c}_csv"] - both[f"{c}_api"]).abs() <= 1e-9)).sum())
             for c in ["Open", "High", "Low", "Close", "Volume"]}
    return {"ticker": ticker, "compared_through": str(end), "rows_csv": int(len(a)), "rows_api": int(len(b)),
            "only_in_csv": int((m["_merge"] == "left_only").sum()),
            "only_in_api": int((m["_merge"] == "right_only").sum()),
            "value_mismatches": diffs, "api_file": str(dest.relative_to(repo_path(".")))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tickers", nargs="*", help="override config ticker list")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--verify-existing", action="store_true",
                    help="compare existing (browser-export) files with a fresh API download")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tickers = args.tickers or cfg["tickers"]
    raw_dir = cfg_path(cfg, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = cfg_path(cfg, "metadata_dir")
    manifest_path = meta_dir / "download_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {"entries": {}}
    manifest.update({
        "source": cfg["source"]["name"], "source_url": "https://hfdatalibrary.com",
        "api_base": cfg["source"]["api_base"], "citation_doi": cfg["source"]["citation_doi"],
        "license": "CC BY 4.0 (attribution required); IEX Historical Data Terms of Use apply",
        "version": cfg["source"]["version"], "resolution": cfg["source"]["timeframe"],
        "timestamp_convention": "naive America/New_York wall clock, bar-start label",
        "limitations": SOURCE_LIMITATIONS,
    })

    existing = cfg.get("existing_files") or {}
    needs_key = any(t not in existing and (args.force or not raw_path_for(cfg, t).exists()) for t in tickers)
    client = Client(cfg, get_api_key(cfg) if (needs_key or args.verify_existing) else None)
    failures = []
    for t in tickers:
        dest = raw_path_for(cfg, t)
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        rel = str(dest.relative_to(repo_path(".")))
        if t in existing:
            if not dest.exists():
                failures.append({"ticker": t, "reason": f"registered existing file not found at {rel}"})
                log.error("%s: existing file missing at %s", t, rel)
                continue
            prev = manifest["entries"].get(t, {})
            info = describe_file(dest) if prev.get("size_bytes") != dest.stat().st_size else prev
            manifest["entries"][t] = {**prev, **info, "ticker": t, "status": "existing", "file": rel,
                                      "origin": existing[t]["origin"],
                                      "obtained_date": existing[t]["obtained_date"],
                                      "format": dest.suffix.lstrip("."), "resolution": "1min",
                                      "version": cfg["source"]["version"]}
            log.info("%s: registered existing file (%s rows, %s .. %s)", t, info["rows"],
                     info["first_ts"], info["last_ts"])
            continue
        if dest.exists() and not args.force:
            entry = manifest["entries"].get(t)
            if entry and entry.get("sha256") and entry.get("size_bytes") == dest.stat().st_size:
                log.info("%s: already downloaded, skipping", t)
                continue
            info = describe_file(dest)
            manifest["entries"][t] = {**(entry or {}), **info, "ticker": t, "status": "downloaded",
                                      "file": rel, "note": "re-registered from existing raw file"}
            continue
        if dest.exists() and args.force:
            dest.chmod(stat.S_IRUSR | stat.S_IWUSR)
        try:
            info = download_ticker(client, cfg, t, dest)
            manifest["entries"][t] = {"ticker": t, "status": "downloaded", "file": rel, "format": "parquet",
                                      "endpoint": f"/bars/{t}?version={cfg['source']['version']}",
                                      "resolution": "1min", "version": cfg["source"]["version"],
                                      "download_utc": now, **info}
            log.info("%s: downloaded %s rows (%s .. %s)", t, info["rows"], info["first_ts"], info["last_ts"])
        except (ApiError, ValueError) as e:
            reason = str(e)
            if isinstance(e, ApiError) and e.status == 404 and t == "META":
                reason += "; only legacy symbol FB is listed (not substituted)"
            failures.append({"ticker": t, "reason": reason, "attempted_utc": now})
            manifest["entries"][t] = {"ticker": t, "status": "failed", "reason": reason, "attempted_utc": now}
            log.error("%s: FAILED - %s", t, reason)

    if args.verify_existing:
        manifest["existing_file_verification"] = [verify_existing_against_api(client, cfg, t)
                                                  for t in tickers if t in existing]
        log.info("existing-file verification: %s", manifest["existing_file_verification"])

    ok = [t for t, e in manifest["entries"].items() if e.get("status") in ("downloaded", "existing")]
    manifest["n_requested"] = len(cfg["tickers"])
    manifest["n_available"] = len(ok)
    manifest["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    write_json(manifest_path, manifest)
    failed = pd.DataFrame([e for e in manifest["entries"].values() if e.get("status") == "failed"],
                          columns=["ticker", "reason", "attempted_utc"])
    failed[["ticker", "reason", "attempted_utc"]].to_csv(meta_dir / "failed_tickers.csv", index=False)
    log.info("available tickers: %d/%d; failed: %s", len(ok), len(cfg["tickers"]),
             failed["ticker"].tolist() or "none")


if __name__ == "__main__":
    main()
