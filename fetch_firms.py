"""Download NASA FIRMS satellite fire detections for a region and aggregate them
to a weekly grid.

Needs a free FIRMS MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key/)
in the environment variable FIRMS_MAP_KEY. The key is never written to disk.

Usage:
    export FIRMS_MAP_KEY=...
    python fetch_firms.py                                # California, 2014-2025, MODIS
    python fetch_firms.py --bbox -125,32,-114,42 --start 2014-01-01 --end 2025-12-31
"""
import argparse
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).parent
API = "https://firms.modaps.eosdis.nasa.gov"


def wait_for_quota(key, limit=4300):
    """FIRMS allows 5000 transactions per 10 minutes; pause when close."""
    while True:
        try:
            s = requests.get(f"{API}/mapserver/mapkey_status/", params={"MAP_KEY": key}, timeout=30).json()
            if s.get("current_transactions", 0) < limit:
                return
        except Exception:
            pass
        print("  near the FIRMS rate limit, waiting 60 s")
        time.sleep(60)


def fetch(key, source, bbox, start, end):
    frames = []
    days = pd.date_range(start, end, freq="5D")
    for i, d in enumerate(days):
        if i % 20 == 0:
            wait_for_quota(key)
            print(f"  {d.date()} ({i}/{len(days)})")
        url = f"{API}/api/area/csv/{key}/{source}/{bbox}/5/{d.date()}"
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                if r.text.strip():
                    frames.append(pd.read_csv(io.StringIO(r.text)))
                break
            except Exception as e:
                print(f"  retry {d.date()}: {e}")
                time.sleep(10)
    df = pd.concat(frames, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df[df.acq_date <= end].drop_duplicates()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", default="-125,32,-114,42", help="west,south,east,north")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--source", default="MODIS_SP", help="FIRMS archive (MODIS_SP is 1 km, since 2000)")
    a = ap.parse_args()
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        raise SystemExit("Set FIRMS_MAP_KEY first (free from NASA FIRMS).")

    raw = fetch(key, a.source, a.bbox, a.start, a.end)
    raw.to_csv(OUT / "firms_raw.csv", index=False)
    print(f"{len(raw):,} detections saved to firms_raw.csv")


if __name__ == "__main__":
    main()
