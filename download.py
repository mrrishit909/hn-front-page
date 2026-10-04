"""Step 1: every Hacker News story of 27 whole months (March, July and September of 2018 to 2026), as compact metadata.

    ./venv/bin/python download.py   -> data/stories_YYYY-MM.csv (one per month), results/pull.json     (a month already on disk is skipped)

Source: the HN Search API run by Algolia, https://hn.algolia.com/api (search_by_date, tags=story). No key, no login. Terms: Algolia documents a
limit of 10,000 requests per hour per IP; this script is sequential, sleeps 0.2 s between requests (the API answers in about 0.8 s, so about one request a second) and names itself in the
User-Agent. hn.algolia.com serves no robots.txt (404). Y Combinator's Terms of Use for the Hacker News website forbid scraping the website; this
project never touches news.ycombinator.com, it only reads the public JSON API that exposes the same public data. No data licence is stated for HN
content (the text belongs to its authors), so the script keeps only metadata (id, time, points, comments, title, link address), never the text of
a linked page, never the author; data/ is not committed and the repo publishes aggregates only (no titles, no links). Cite: Algolia, HN Search API;
Y Combinator, Hacker News.

A query returns at most 1000 hits, so each month is cut into 6-hour windows (about 100 to 300 stories) and any window that reports more hits than it
returned is halved until it fits. Windows are [from, to) in UTC seconds, so no story is counted twice. 'points' is the value at the moment of the query
(not at submission, not at some fixed age); deleted, dead and flagged-away stories are not in the index.
"""
import calendar
import csv
import hashlib
import json
import ssl
import time
import urllib.request
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
CTX = ssl.create_default_context(cafile=certifi.where())
UA = "research-portfolio (Rishit Raj Mathur)"
API = "https://hn.algolia.com/api/v1/search_by_date?tags=story&hitsPerPage=1000&attributesToRetrieve=objectID,created_at_i,title,url,points,num_comments&attributesToHighlight=none&numericFilters="
MONTHS = [(y, m) for y in range(2018, 2027) for m in (3, 7, 9)]
WINDOW = 6 * 3600
stats = {"requests": 0}


def get(lo, hi):
    stats["requests"] += 1
    for attempt in range(5):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(API + f"created_at_i%3E%3D{lo},created_at_i%3C{hi}", headers={"User-Agent": UA}), context=CTX, timeout=60))
            time.sleep(0.2); return r
        except OSError:
            if attempt == 4: raise
            time.sleep(5 * (attempt + 1))


def window(lo, hi, out):
    d = get(lo, hi)
    if len(d["hits"]) < d["nbHits"] or d["nbHits"] >= 1000:      # truncated: halve
        mid = (lo + hi) // 2; stats["splits"] += 1; return window(lo, mid, out) + window(mid, hi, out)
    out += d["hits"]; return d["nbHits"]


def month(y, m):
    lo = calendar.timegm((y, m, 1, 0, 0, 0)); hi = calendar.timegm((y + (m == 12), m % 12 + 1, 1, 0, 0, 0)); out = []; stats["splits"] = 0; reported = 0; r0 = stats["requests"]
    for a in range(lo, hi, WINDOW): reported += window(a, min(a + WINDOW, hi), out)
    name = f"stories_{y}-{m:02d}.csv"
    with open(HERE / "data" / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["objectID", "created_at_i", "points", "num_comments", "title", "url"])
        for h in out: w.writerow([h["objectID"], h["created_at_i"], *("" if h.get(k) is None else h[k] for k in ("points", "num_comments")), h.get("title") or "", h.get("url") or ""])
    return name, {"rows": len(out), "reported_by_api": reported, "requests": stats["requests"] - r0, "splits": stats["splits"]}


def main():
    (HERE / "data").mkdir(exist_ok=True); (HERE / "results").mkdir(exist_ok=True)
    meta_p = HERE / "data" / "pull_meta.json"; meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    for y, m in MONTHS:
        name = f"stories_{y}-{m:02d}.csv"
        if name in meta and (HERE / "data" / name).exists(): continue
        name, info = month(y, m); meta[name] = info; meta_p.write_text(json.dumps(meta)); print(name, info, flush=True)
    files = {}
    for y, m in MONTHS:
        name = f"stories_{y}-{m:02d}.csv"; raw = (HERE / "data" / name).read_bytes()
        files[name] = {**meta[name], "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps({"pulled": date.today().isoformat(), "source": "https://hn.algolia.com/api/v1/search_by_date", "files": files}, indent=2) + "\n")
    print(sum(f["rows"] for f in files.values()), "stories")


if __name__ == "__main__":
    main()
