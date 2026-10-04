"""Step 1b: a live probe of how fast Hacker News stories gain points.

    ./venv/bin/python probe.py   -> data/probe.csv (one row per story per snapshot), results/probe_pull.json

The HN Search API (Algolia) returns a story's points as of the moment you ask, with no history. To see the climb itself this script asks again and
again: every 10 minutes it re-reads all stories submitted in the last ~30 hours (6-hour windows, sequential, the same descriptive User-Agent and
the same rate-limit courtesy as download.py), 12 snapshots in all. Same source, terms and caveats as download.py. Only ids, times, points and
comment counts are kept (no titles, no authors); data/ is not committed.
"""
import csv
import json
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi

HERE = Path(__file__).parent
CTX = ssl.create_default_context(cafile=certifi.where())
UA = "research-portfolio (Rishit Raj Mathur)"
API = "https://hn.algolia.com/api/v1/search_by_date?tags=story&hitsPerPage=1000&attributesToRetrieve=objectID,created_at_i,points,num_comments&attributesToHighlight=none&numericFilters="
SNAPSHOTS, EVERY, BACK, STEP = 12, 600, 30 * 3600, 6 * 3600


def get(filters):
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(API + filters, headers={"User-Agent": UA}), context=CTX, timeout=60))
        except OSError:
            if attempt == 4: raise
            time.sleep(5 * (attempt + 1))


def snapshot(t0):
    now = int(time.time()); rows = []; lo = t0 - BACK
    while lo < now:
        hi = lo + STEP; f = f"created_at_i%3E%3D{lo}" + ("" if hi >= now else f",created_at_i%3C{hi}")
        d = get(f); assert d["nbHits"] <= len(d["hits"]) < 1000, "window too big"; rows += d["hits"]; lo = hi; time.sleep(0.5)
    return now, rows


def main():
    (HERE / "data").mkdir(exist_ok=True); (HERE / "results").mkdir(exist_ok=True)
    t0 = int(time.time()); n = 0
    with open(HERE / "data" / "probe.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["snap", "snap_t", "objectID", "created_at_i", "points", "num_comments"])
        for k in range(SNAPSHOTS):
            started = time.time(); now, rows = snapshot(t0)
            for h in rows: w.writerow([k, now, h["objectID"], h["created_at_i"], *("" if h.get(c) is None else h[c] for c in ("points", "num_comments"))])
            fh.flush(); n += len(rows); print(k, now, len(rows), flush=True)
            if k < SNAPSHOTS - 1: time.sleep(max(0, EVERY - (time.time() - started)))
    json.dump({"started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "snapshots": SNAPSHOTS, "every_seconds": EVERY, "look_back_hours": BACK // 3600, "rows": n}, open(HERE / "results" / "probe_pull.json", "w"), indent=2)


if __name__ == "__main__":
    main()
