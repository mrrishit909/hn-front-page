"""Step 5: the project's check. Recount everything with different code, in plain Python (csv, json, math, urllib.parse and loops: no pandas, numpy, scipy or sklearn):

    ./venv/bin/python check.py

from data/stories_*.csv and data/probe.csv, and compare with results/ at a relative tolerance of 1e-9 (counts exact): the audit, the months table, the tail
(percentiles, shares of points, curves), every rate table (hour, weekday, kinds, title features, tags, domains), the 30 title words, and the model results.
The logistic fits are not re-fitted (too slow in plain Python); instead (1) the score equations are verified at the stored coefficients, X'(y - p) - lambda*b = 0
for every coefficient, per training row sum, to a gradient of 1e-8 per row (the optimum of the ridge-penalised likelihood, which is unique), (2) the domain
encodings and all features are rebuilt here, and (3) every metric, calibration bin and per-month AUC is recomputed from the stored coefficients. The boosted
trees cannot be re-fitted: their metrics are recomputed from the test predictions stored in data/gbm_test_pred.csv (a fit by sklearn, disclosed).
The live probe table and the climbing stories are recomputed from data/probe.csv.
"""
import calendar
import csv
import glob
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
HIT, MIN_DOM, SMOOTH, LAM, NWORDS = 100, 20, 20, 1.0, 30
TRAIN_END = os.environ.get("HN_TRAIN_END", "2022-09")
STOP = set("the an of to in for and on is with at by from as it or be are you your this that my we our can do not has have was its new show hn ask tell launch".split())
KINDS = ("show", "ask", "tell", "launch")
MEDIA = ("[pdf]", "[video]", "[audio]", "[slides]", "[podcast]")
n_ok = 0


def same(label, got, want, rel=1e-9):
    global n_ok
    n_ok += 1
    if isinstance(got, str): assert got == str(want), f"{label}: recount {got!r} != results {want!r}"; return
    want = float(want)
    if math.isnan(want): assert math.isnan(got), f"{label}: {got} vs nan"; return
    assert abs(got - want) <= rel * abs(want) + 1e-12, f"{label}: recount {got} != results {want}"


def table(name): return list(csv.DictReader(open(R / f"{name}.csv")))


def wilson(h, n, z=1.96):
    p = h / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


def median(v):
    s = sorted(v); k = len(s); return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2


def percentile(sorted_asc, q):
    pos = (len(sorted_asc) - 1) * q / 100; f = math.floor(pos); c = min(f + 1, len(sorted_asc) - 1); return sorted_asc[f] + (sorted_asc[c] - sorted_asc[f]) * (pos - f)


class Row:
    __slots__ = ("id", "t", "pts", "com", "title", "url", "month", "ctitle", "year", "media", "kind", "hour", "wd", "has_url", "q", "nchar", "nwords", "digit", "domain", "tokens", "hit", "lc", "dom_h", "dom_all", "dom_r")


def clean(title):
    year = media = False; s = title
    while True:
        r = s.rstrip(); low = r.lower()
        if len(r) >= 6 and r.endswith(")") and r[-6] == "(" and all(ch in "0123456789" for ch in r[-5:-1]) and r[-5:-3] in ("19", "20"): year = True; s = r[:-6].rstrip(); continue
        tag = next((m for m in MEDIA if low.endswith(m)), None)
        if tag: media = True; s = r[: -len(tag)].rstrip(); continue
        return s, year, media


def make_row(rec, month):
    r = Row(); r.id = int(rec[0]); r.t = int(rec[1]); r.pts = float(rec[2]) if rec[2] != "" else None; r.com = float(rec[3]) if rec[3] != "" else None; r.title = rec[4]; r.url = rec[5]; r.month = month
    return r


def derive(r):
    r.ctitle, r.year, r.media = clean(r.title); low = r.title.lower(); r.kind = None
    for k in KINDS:
        if low.startswith(k + " hn") and not (len(low) > len(k) + 3 and (low[len(k) + 3].isalnum() or low[len(k) + 3] == "_")): r.kind = k
    r.hour = (r.t % 86400) // 3600; r.wd = (r.t // 86400 + 3) % 7; r.has_url = r.url != ""; r.q = "?" in r.ctitle; r.nchar = len(r.ctitle) / 80; r.nwords = len(r.ctitle.split()) / 15
    r.digit = any(ch in "0123456789" for ch in r.ctitle); h = urlsplit(r.url).hostname if r.url else None
    r.domain = "(self)" if not r.url else ((h[4:] if h.startswith("www.") else h) if h else "(other)")
    words, cur = set(), []
    for ch in r.ctitle.lower() + " ":
        if "a" <= ch <= "z": cur.append(ch)
        else:
            if len(cur) >= 2: words.add("".join(cur))
            cur = []
    r.tokens = tuple(words); r.hit = r.pts >= HIT; r.lc = math.log1p(r.com); r.dom_h = r.dom_all = r.dom_r = 0.0


def encode(train, test, p0, domain_counts=None):
    """past-only domain log-odds for train rows (time order), frozen-train log-odds for test rows; 0 for domains with < 20 training stories. Returns two dicts id -> value."""
    tot = {}
    for r in train: tot[r.domain] = tot.get(r.domain, 0) + 1
    base = math.log(p0 / (1 - p0)); n0, h0, a, b = {}, {}, {}, {}
    for r in sorted(train, key=lambda r: (r.t, r.id)):
        d = r.domain
        if tot[d] >= MIN_DOM: p = (h0.get(d, 0) + SMOOTH * p0) / (n0.get(d, 0) + SMOOTH); a[r.id] = math.log(p / (1 - p)) - base
        else: a[r.id] = 0.0
        n0[d] = n0.get(d, 0) + 1; h0[d] = h0.get(d, 0) + (1 if r.hit else 0)
    for r in test:
        d = r.domain
        if tot.get(d, 0) >= MIN_DOM: p = (h0.get(d, 0) + SMOOTH * p0) / (n0.get(d, 0) + SMOOTH); b[r.id] = math.log(p / (1 - p)) - base
        else: b[r.id] = 0.0
    return a, b


def top_words(train):
    cnt = {}
    for r in train:
        for w in r.tokens:
            if w not in STOP: cnt[w] = cnt.get(w, 0) + 1
    return [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:NWORDS]]


def logit_of(r, co, dom):
    z = co["intercept"]
    for w in r.tokens:
        c = co.get("w_" + w)
        if c is not None: z += c
    z += co.get(f"hour_{r.hour:02d}", 0.0) + co.get(f"weekday_{r.wd}", 0.0)
    if r.kind: z += co.get(r.kind, 0.0)
    if r.has_url: z += co.get("has_url", 0.0)
    if r.q: z += co.get("question", 0.0)
    if r.digit: z += co.get("digit", 0.0)
    z += co.get("nchar", 0.0) * r.nchar + co.get("nwords", 0.0) * r.nwords + co.get("dom_logit", 0.0) * dom + co.get("log1p_comments", 0.0) * r.lc
    if r.year: z += co.get("year_tag", 0.0)
    if r.media: z += co.get("media_tag", 0.0)
    return z


def grad(rows, ys, co, doms):
    """sum_i x_i (y_i - p_i) - lambda * b, for every named coefficient (intercept free)."""
    g = {k: 0.0 for k in co}
    for r, y, dom in zip(rows, ys, doms):
        p = 1 / (1 + math.exp(-logit_of(r, co, dom))); e = y - p; g["intercept"] += e
        for w in r.tokens:
            if "w_" + w in g: g["w_" + w] += e
        for nme in (f"hour_{r.hour:02d}", f"weekday_{r.wd}"):
            if nme in g: g[nme] += e
        if r.kind and r.kind in g: g[r.kind] += e
        for nme, on in (("has_url", r.has_url), ("question", r.q), ("digit", r.digit), ("year_tag", r.year), ("media_tag", r.media)):
            if on and nme in g: g[nme] += e
        for nme, v in (("nchar", r.nchar), ("nwords", r.nwords), ("dom_logit", dom), ("log1p_comments", r.lc)):
            if nme in g: g[nme] += e * v
    return {k: g[k] - (0.0 if k == "intercept" else LAM * co[k]) for k in g}


def avg_ranks(p):
    idx = sorted(range(len(p)), key=lambda i: p[i]); rank = [0.0] * len(p); i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and p[idx[j + 1]] == p[idx[i]]: j += 1
        for k in range(i, j + 1): rank[idx[k]] = (i + j) / 2 + 1
        i = j + 1
    return rank


def auc_of(y, p):
    rk = avg_ranks(p); npos = sum(y); n = len(y); return (sum(r for r, v in zip(rk, y) if v) - npos * (npos + 1) / 2) / (npos * (n - npos))


def metrics(y, p, ids, p_train):
    n = len(y); npos = sum(y); auc = auc_of(y, p); o = sorted(range(n), key=lambda i: -p[i]); tp = 0; ap = 0.0; prev_rec = 0.0; i = 0
    while i < n:
        j = i
        while j + 1 < n and p[o[j + 1]] == p[o[i]]: j += 1
        tp += sum(y[o[k]] for k in range(i, j + 1)); rec = tp / npos; ap += (rec - prev_rec) * tp / (j + 1); prev_rec = rec; i = j + 1
    asc = sorted(range(n), key=lambda i: (p[i], ids[i])); top = asc[::-1][: n // 10]; hits_top = sum(y[i] for i in top)
    brier = sum((p[i] - y[i]) ** 2 for i in range(n)) / n; b0 = sum((p_train - y[i]) ** 2 for i in range(n)) / n; ll = -sum(y[i] * math.log(p[i]) + (1 - y[i]) * math.log(1 - p[i]) for i in range(n)) / n
    return {"auc": auc, "ap": ap, "lift_top_decile": hits_top / len(top) / (npos / n), "recall_top_decile": hits_top / npos, "brier": brier, "brier_const": b0, "brier_skill": 1 - brier / b0, "logloss": ll, "mean_pred": sum(p) / n, "base_rate": npos / n}, asc


def main():
    global n_ok
    pull = json.load(open(R / "pull.json")); S = {}; rows_all = []
    for f in sorted(glob.glob(str(D / "stories_*.csv"))):
        month = Path(f).stem[8:]; n0 = len(rows_all)
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.reader(fh); next(rd)
            for rec in rd: rows_all.append(make_row(rec, month))
        same(f"{month} rows vs pull.json", len(rows_all) - n0, pull["files"][f"stories_{month}.csv"]["rows"]); same(f"{month} rows vs API count", len(rows_all) - n0, pull["files"][f"stories_{month}.csv"]["reported_by_api"])
    files = pull["files"].values(); S["rows"] = len(rows_all); S["months"] = len({r.month for r in rows_all})
    S["first_story"] = datetime.fromtimestamp(min(r.t for r in rows_all), timezone.utc).strftime("%Y-%m-%d"); S["last_story"] = datetime.fromtimestamp(max(r.t for r in rows_all), timezone.utc).strftime("%Y-%m-%d")
    S["api_reported_rows"] = sum(f["reported_by_api"] for f in files); S["api_requests"] = sum(f["requests"] for f in files); S["window_splits"] = sum(f["splits"] for f in files)
    S["null_points"] = sum(r.pts is None for r in rows_all); S["null_comments"] = sum(r.com is None for r in rows_all); ids = set(); dup = 0
    for r in rows_all:
        if r.id in ids: dup += 1
        ids.add(r.id)
    S["duplicate_ids"] = dup; S["empty_titles"] = sum(r.title == "" for r in rows_all)
    rows = [r for r in rows_all if r.pts is not None]; del rows_all
    for r in rows:
        if r.com is None: r.com = 0.0
        derive(r)
    S["self_posts"] = sum(not r.has_url for r in rows); S["zero_point_stories"] = sum(r.pts <= 1 for r in rows)
    seen = set(); rep = []
    for r in sorted(rows, key=lambda r: (r.month, r.t, r.id)):
        if r.has_url:
            key = (r.month, r.url)
            if key in seen: rep.append(r)
            seen.add(key)
    first_hits = [r.hit for r in rows if r.has_url]; rep_ids = {r.id for r in rep}
    S["repeat_url_rows"] = len(rep); S["hit_rate_repeat_submission"] = sum(r.hit for r in rep) / len(rep); nf = [r.hit for r in rows if r.has_url and r.id not in rep_ids]; S["hit_rate_first_submission"] = sum(nf) / len(nf)
    perday = {}
    for r in rows: perday[(r.month, r.t // 86400)] = perday.get((r.month, r.t // 86400), 0) + 1
    bymonth = {}
    for r in rows: bymonth.setdefault(r.month, []).append(r)
    med = {m: median([v for (mm, _), v in perday.items() if mm == m]) for m in bymonth}; flagged = {m: sum(1 for (mm, _), v in perday.items() if mm == m and v < 0.4 * med[m]) for m in bymonth}
    S["days_with_stories"] = len(perday); S["days_expected"] = sum(calendar.monthrange(int(m[:4]), int(m[5:]))[1] for m in bymonth); S["days_flagged_low"] = sum(flagged.values())
    for rec in table("months"):
        rs = bymonth[rec["month"]]; m = rec["month"]; same(f"months {m} stories", len(rs), rec["stories"]); same(f"months {m} hits", sum(r.hit for r in rs), rec["hits"]); same(f"months {m} median", median([r.pts for r in rs]), rec["median_points"])
        same(f"months {m} mean", sum(r.pts for r in rs) / len(rs), rec["mean_points"]); same(f"months {m} self", sum(not r.has_url for r in rs) / len(rs), rec["self_share"]); same(f"months {m} hit_rate", sum(r.hit for r in rs) / len(rs), rec["hit_rate"])
        same(f"months {m} med/day", med[m], rec["median_per_day"]); same(f"months {m} flagged", flagged[m], rec["days_flagged"])
    # ---- tail
    pts = sorted((r.pts for r in rows), reverse=True); n = len(pts); tot = sum(pts); asc = pts[::-1]
    for q in (50, 75, 90, 95, 99): S[f"points_p{q}"] = percentile(asc, q)
    S["points_max"] = pts[0]; S["points_mean"] = tot / n; S["hits"] = sum(1 for v in pts if v >= HIT); S["hit_rate"] = S["hits"] / n
    for pc in (1, 5, 10): S[f"share_points_top{pc}pct"] = sum(pts[: n * pc // 100]) / tot
    run = 0.0; k = 0
    while run < tot / 2: run += pts[k]; k += 1
    S["share_stories_top_half_of_points"] = k / n; cum = []; run = 0.0
    for v in pts: run += v; cum.append(run / tot)
    for rec in table("ccdf"): same(f"ccdf {rec['threshold']}", sum(1 for v in pts if v >= float(rec["threshold"])) / n, rec["share_of_stories"])
    for rec in table("lorenz"): same(f"lorenz {rec['top_share_of_stories']}", cum[max(int(round(n * float(rec["top_share_of_stories"]))) - 1, 0)], rec["share_of_points"])
    # ---- split
    train = [r for r in rows if r.month <= TRAIN_END]; test = [r for r in rows if r.month > TRAIN_END]; p0 = sum(r.hit for r in train) / len(train)
    S["train_months"] = len({r.month for r in train}); S["test_months"] = len({r.month for r in test}); S["train_rows"] = len(train); S["test_rows"] = len(test); S["train_end"] = TRAIN_END; S["train_hit_rate"] = p0; S["test_hit_rate"] = sum(r.hit for r in test) / len(test)
    # ---- rate tables
    def rate(label, rs, rec):
        hh = sum(r.hit for r in rs); nn = len(rs); lo, hi = wilson(hh, nn); same(f"{label} n", nn, rec["n"]); same(f"{label} hits", hh, rec["hits"]); same(f"{label} rate", hh / nn, rec["rate"]); same(f"{label} lo", lo, rec["lo"]); same(f"{label} hi", hi, rec["hi"])
    for name, key, labels in (("when_hour", lambda r: r.hour, [h for h in range(24)]), ("when_weekday", lambda r: r.wd, [h for h in range(7)])):
        for v, rec in zip(labels, table(name)):
            rate(f"{name} {v}", [r for r in rows if key(r) == v], rec); same(f"{name} {v} train", sum(r.hit for r in train if key(r) == v) / sum(1 for r in train if key(r) == v), rec["rate_train"]); same(f"{name} {v} test", sum(r.hit for r in test if key(r) == v) / sum(1 for r in test if key(r) == v), rec["rate_test"])
    L = lambda r: len(r.ctitle)
    tests = [lambda r: r.kind == "show", lambda r: r.kind == "ask", lambda r: r.kind == "tell", lambda r: r.kind == "launch", lambda r: r.has_url and r.kind is None, lambda r: not r.has_url and r.kind is None, lambda r: r.q, lambda r: not r.q, lambda r: r.digit, lambda r: not r.digit,
             lambda r: L(r) <= 30, lambda r: 30 < L(r) <= 50, lambda r: 50 < L(r) <= 70, lambda r: L(r) > 70, lambda r: r.year, lambda r: r.media, lambda r: not r.year and not r.media]
    for i, (fn, rec) in enumerate(zip(tests, table("features"))): rate(f"features {rec['label']}", [r for r in rows if fn(r)], rec)
    hh = [r for r in rows if r.hit]; nn = [r for r in rows if not r.hit]
    S["share_hits_with_year_tag"] = sum(r.year for r in hh) / len(hh); S["share_nonhits_with_year_tag"] = sum(r.year for r in nn) / len(nn); S["share_hits_with_media_tag"] = sum(r.media for r in hh) / len(hh); S["share_nonhits_with_media_tag"] = sum(r.media for r in nn) / len(nn)
    g = {}
    for r in rows:
        if r.has_url: e = g.setdefault(r.domain, [0, 0, 0.0]); e[0] += 1; e[1] += r.hit; e[2] += r.pts
    big = {d: e for d, e in g.items() if e[0] >= 200}; S["domains_200plus"] = len(big); S["share_stories_in_200plus_domains"] = sum(e[0] for e in big.values()) / sum(r.has_url for r in rows); S["distinct_domains"] = len(g); S["domains_one_story"] = sum(1 for e in g.values() if e[0] == 1)
    lists = [("highest hit rate", sorted(big, key=lambda d: (-big[d][1] / big[d][0], d))[:12]), ("lowest hit rate", sorted(big, key=lambda d: (big[d][1] / big[d][0], d))[:8]), ("most hits", sorted(g, key=lambda d: (-g[d][1], d))[:10])]
    expected = [(lst, d) for lst, ds in lists for d in ds]; got = table("domains"); same("domains rows", len(got), len(expected))
    for (lst, d), rec in zip(expected, got):
        e = g[d]; lo, hi = wilson(e[1], e[0]); same(f"domain {d} list", rec["list"], lst); same(f"domain {d}", rec["domain"], d); same(f"domain {d} n", e[0], rec["n"]); same(f"domain {d} hits", e[1], rec["hits"]); same(f"domain {d} points", e[2], rec["points"]); same(f"domain {d} rate", e[1] / e[0], rec["rate"]); same(f"domain {d} lo", lo, rec["lo"])
    # ---- model
    words = top_words(train); same("30 words", ",".join(words), ",".join(json.load(open(R / "words.json"))["words"])); S["n_words"] = len(words)
    dtr, dte = encode(train, test, p0)
    for r in train: r.dom_h = dtr[r.id]
    for r in test: r.dom_h = dte[r.id]
    pa = {}; tot_d = {}
    for r in rows: tot_d[r.domain] = tot_d.get(r.domain, 0) + 1; pa[r.domain] = pa.get(r.domain, 0) + r.hit
    base = math.log(p0 / (1 - p0))
    for r in rows:
        if tot_d[r.domain] >= MIN_DOM: p = (pa[r.domain] + SMOOTH * p0) / (tot_d[r.domain] + SMOOTH); r.dom_all = math.log(p / (1 - p)) - base
    rtrain = [r for r in rows if r.id % 5 != 0]; rtest = [r for r in rows if r.id % 5 == 0]; rp0 = sum(r.hit for r in rtrain) / len(rtrain); ra, rb = encode(rtrain, rtest, rp0)
    for r in rtrain: r.dom_r = ra[r.id]
    for r in rtest: r.dom_r = rb[r.id]
    same("L4 words", ",".join(sorted(top_words(rtrain))), ",".join(sorted(k[2:] for k in [rec["feature"] for rec in table("coefs") if rec["model"] == "L4 random split"] if k.startswith("w_"))))
    coefs = {}
    for rec in table("coefs"): coefs.setdefault(rec["model"], {})[rec["feature"]] = float(rec["coef"])
    setups = {"M1 kind": (train, test, "dom_h", p0), "M2 + time": (train, test, "dom_h", p0), "M3 + title": (train, test, "dom_h", p0), "M4 + domain": (train, test, "dom_h", p0), "L1 + comments": (train, test, "dom_h", p0), "L2 + mod tags": (train, test, "dom_h", p0),
              "L3 domain on all months": (train, test, "dom_all", p0), "L4 random split": (rtrain, rtest, "dom_r", rp0)}
    want = {rec["model"]: rec for rec in table("models")}; preds = {}
    for model, (tr, te, dkey, pbase) in setups.items():
        co = coefs[model]; g = grad(tr, [1.0 if r.hit else 0.0 for r in tr], co, [getattr(r, dkey) for r in tr])
        for k, v in g.items():
            assert abs(v) / len(tr) < 1e-8, f"{model} {k}: score equation not satisfied, |grad|/n = {abs(v) / len(tr)}"; n_ok += 1
        p = [1 / (1 + math.exp(-logit_of(r, co, getattr(r, dkey)))) for r in te]; y = [1 if r.hit else 0 for r in te]; m, order = metrics(y, p, [r.id for r in te], pbase); preds[model] = (te, p, y)
        for k, v in m.items(): same(f"{model} {k}", v, want[model][k])
    m, _ = metrics([1 if r.hit else 0 for r in test], [p0] * len(test), [r.id for r in test], p0)
    for k, v in m.items(): same(f"M0 {k}", v, want["M0 constant"][k])
    gb = {int(rec["objectID"]): float(rec["p"]) for rec in csv.DictReader(open(D / "gbm_test_pred.csv"))}; same("gbm rows", len(gb), len(test)); pg = [gb[r.id] for r in test]; m, _ = metrics([1 if r.hit else 0 for r in test], pg, [r.id for r in test], p0)
    for k, v in m.items(): same(f"G1 {k}", v, want["G1 boosted trees"][k])
    # ---- calibration and test months of M4
    te, p4, y4 = preds["M4 + domain"]; order = sorted(range(len(te)), key=lambda i: (p4[i], te[i].id)); nte = len(te)
    for k, rec in enumerate(table("calibration")):
        s = order[(nte * k) // 10: (nte * (k + 1)) // 10]; same(f"cal {k} n", len(s), rec["n"]); same(f"cal {k} pred", sum(p4[i] for i in s) / len(s), rec["mean_pred"]); same(f"cal {k} obs", sum(y4[i] for i in s) / len(s), rec["observed"])
    for rec in table("test_months"):
        idx = [i for i, r in enumerate(te) if r.month == rec["month"]]; yy = [y4[i] for i in idx]; pp = [p4[i] for i in idx]
        same(f"test {rec['month']} n", len(idx), rec["stories"]); same(f"test {rec['month']} base", sum(yy) / len(yy), rec["base_rate"]); same(f"test {rec['month']} pred", sum(pp) / len(pp), rec["mean_pred"]); same(f"test {rec['month']} auc", auc_of(yy, pp), rec["auc"])
    tcount = {}
    for r in train: tcount[r.domain] = tcount.get(r.domain, 0) + 1
    known = [r for r in test if r.has_url and tcount.get(r.domain, 0) >= MIN_DOM]; other = [r for r in test if r.has_url and tcount.get(r.domain, 0) < MIN_DOM]; selfp = [r for r in test if not r.has_url]
    S["test_share_self"] = len(selfp) / len(test); S["test_share_known_domain"] = len(known) / len(test); S["test_share_other_domain"] = len(other) / len(test)
    for k, rs in (("known_domain", known), ("other_domain", other), ("self", selfp)): S[f"test_hit_rate_{k}"] = sum(r.hit for r in rs) / len(rs)
    S["domains_in_model"] = sum(1 for v in tcount.values() if v >= MIN_DOM)
    probe(S)
    got = {rec["key"]: rec["value"] for rec in table("summary")}; assert set(got) == set(S), f"summary keys differ: {set(got) ^ set(S)}"
    for k, v in S.items(): same(f"summary {k}", v, got[k])
    print(f"check.py: {n_ok} recomputed numbers agree with results/")


BUCKETS = [(0, 1, "under 1 h"), (1, 3, "1-3 h"), (3, 6, "3-6 h"), (6, 12, "6-12 h"), (12, 24, "12-24 h"), (24, 99, "over 24 h")]


def probe(S):
    f = D / "probe.csv"
    if not f.exists(): return
    per = {}; snaps = set(); nrows = 0; t_all = []
    for rec in csv.DictReader(open(f)):
        if rec["points"] == "": continue
        nrows += 1; k = int(rec["snap"]); snaps.add(k); t_all.append(int(rec["snap_t"])); per.setdefault(rec["objectID"], []).append((k, int(rec["snap_t"]), int(rec["created_at_i"]), float(rec["points"])))
    last_snap = max(snaps); S["probe_snapshots"] = last_snap + 1; S["probe_rows"] = nrows; S["probe_stories_seen"] = len(per)
    in0 = {o for o, v in per.items() if any(x[0] == 0 for x in v)}; inl = {o for o, v in per.items() if any(x[0] == last_snap for x in v)}; S["probe_stories_in_first_snapshot"] = len(in0); S["probe_vanished"] = len(in0 - inl)
    used = []
    for o, v in per.items():
        v.sort(); f0, l0 = v[0], v[-1]; dt = (l0[1] - f0[1]) / 3600
        if dt >= 1.0: used.append({"o": o, "dt": dt, "age": (f0[1] - f0[2]) / 3600, "pf": f0[3], "pl": l0[3], "n": len(v), "traj": v})
    for u in used: u["gain"] = u["pl"] - u["pf"]; u["rate"] = u["gain"] / u["dt"]
    got = table("probe_age"); i = 0
    for lo, hi, lab in BUCKETS:
        s = [u for u in used if lo <= u["age"] < hi]
        if not s: continue
        rec = got[i]; i += 1; same(f"probe {lab} label", rec["age_at_first_sight"], lab); same(f"probe {lab} n", len(s), rec["n"]); same(f"probe {lab} median first", median([u["pf"] for u in s]), rec["median_points_first"]); same(f"probe {lab} mean first", sum(u["pf"] for u in s) / len(s), rec["mean_points_first"])
        same(f"probe {lab} rate", sum(u["rate"] for u in s) / len(s), rec["mean_gain_per_hour"]); same(f"probe {lab} any", sum(u["gain"] > 0 for u in s) / len(s), rec["share_gaining_any"]); same(f"probe {lab} last", sum(u["pl"] for u in s) / len(s), rec["mean_points_last"]); same(f"probe {lab} 100", sum(u["pl"] >= HIT for u in s) / len(s), rec["share_100plus_last"])
        est = [100 * u["rate"] / u["pf"] for u in s if u["pf"] >= 50]; same(f"probe {lab} n_est", len(est), rec["n_established"])
        if est: same(f"probe {lab} pct/h est", median(est), rec["median_pct_per_hour_established"])
        else: assert rec["median_pct_per_hour_established"] == "", "expected an empty median"
    same("probe age rows", i, len(got)); S["probe_window_hours_median"] = median([u["dt"] for u in used]); S["probe_stories_used"] = len(used)
    c = sorted((u for u in used if u["pl"] >= 50 and u["age"] < 12 and u["n"] >= 6), key=lambda u: (-u["pl"], int(u["o"])))[:30]; S["probe_climbers"] = len(c); traj = table("probe_traj"); rows = []
    for k, u in enumerate(c): rows += [(k + 1, (x[1] - x[2]) / 3600, x[3]) for x in u["traj"]]
    rows.sort(key=lambda r: (r[0], r[1])); same("probe_traj rows", len(rows), len(traj))
    for (a, b, c_), rec in zip(rows, traj): same("probe_traj story", a, rec["story"]); same("probe_traj age", b, rec["age_h"], 1e-6); same("probe_traj points", c_, rec["points"])
    S["probe_start_utc"] = datetime.fromtimestamp(min(t_all), timezone.utc).strftime("%Y-%m-%d %H:%M"); S["probe_end_utc"] = datetime.fromtimestamp(max(t_all), timezone.utc).strftime("%Y-%m-%d %H:%M")


if __name__ == "__main__":
    main()
