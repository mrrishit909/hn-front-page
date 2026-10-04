"""Steps 2-4: audit the 27 sampled months, describe the heavy tail, find what separates 100+ point stories, and test a time-aware model.

    ./venv/bin/python analyze.py   -> results/*.csv, data/gbm_test_pred.csv     (numpy/pandas/sklearn here; check.py recounts it all in plain Python)

'Front page' is not in this API, so a story is a HIT when it has 100 or more points (a snapshot taken on the day of the download). Everything that
describes a story is known at the moment it is submitted: UTC hour and weekday, Show/Ask/Tell/Launch HN, link or self post, domain, and the title
(question mark, length, a digit, 30 frequent words). Never used in the honest model: points, comment count, and the tags HN moderators add to titles
after a story takes off (a trailing "(2019)", "[pdf]", "[video]"); the title is cleaned of those tags before it is measured.
Domain: its hit rate in the PAST only (each training story sees earlier training stories; test stories see the whole training period), smoothed toward
the training base rate with 20 pseudo-stories, domains with fewer than 20 training stories pooled as 'other'. Self posts are the domain '(self)'.
Split by time: train March 2018 to September 2022 (15 months), test March 2023 to September 2026 (12 months). The logistic fits are Newton's method
with a ridge penalty (lambda = 1, intercept free), the boosted trees are sklearn's HistGradientBoosting with fixed settings. Four deliberately
leaky variants (comment count, moderator tags, a domain rate computed on all months, a random instead of a time split) show how much each trap inflates.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
HIT = 100
TRAIN_END = os.environ.get("HN_TRAIN_END", "2022-09")
MIN_DOM, SMOOTH, LAM, NWORDS = 20, 20, 1.0, 30
STOP = set("the an of to in for and on is with at by from as it or be are you your this that my we our can do not has have was its new".split()) | {"show", "hn", "ask", "tell", "launch"}
TAG = re.compile(r"\s*(\((?:19|20)[0-9]{2}\)|\[(?:pdf|video|audio|slides|podcast)\])\s*$", re.I)
HOST = re.compile(r"^[a-z][a-z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]+)", re.I)
KINDS = ("show", "ask", "tell", "launch")


def wilson(h, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = h / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


def rate_row(label, hit):
    n, h = len(hit), int(hit.sum()); lo, hi = wilson(h, n); return {"label": label, "n": n, "hits": h, "rate": h / n if n else float("nan"), "lo": lo, "hi": hi}


def load():
    parts = []
    for f in sorted(D.glob("stories_*.csv")):
        d = pd.read_csv(f, keep_default_na=False, na_values=[""], dtype={"title": str, "url": str}); d["month"] = f.stem[8:]; parts.append(d)
    df = pd.concat(parts, ignore_index=True); df["title"] = df["title"].fillna(""); df["url"] = df["url"].fillna(""); return df


def clean(title):
    year = media = False
    while (m := TAG.search(title)):
        if m.group(1)[0] == "(": year = True
        else: media = True
        title = title[:m.start()]
    return title, year, media


def derive(df):
    c = [clean(t) for t in df["title"]]; df["ctitle"] = [x[0] for x in c]; df["year_tag"] = [x[1] for x in c]; df["media_tag"] = [x[2] for x in c]
    lower = df["title"].str.lower()
    for k in KINDS: df[k] = lower.str.match(rf"{k} hn\b")
    t = df["created_at_i"]; df["hour"] = (t % 86400) // 3600; df["weekday"] = ((t // 86400) + 3) % 7        # 0 = Monday, UTC
    df["has_url"] = df["url"] != ""; df["q"] = df["ctitle"].str.contains("?", regex=False); df["nchar"] = df["ctitle"].str.len() / 80; df["nwords"] = df["ctitle"].str.split().str.len().fillna(0) / 15
    df["has_digit"] = df["ctitle"].str.contains(r"[0-9]"); df["domain"] = [(HOST.match(u).group(1).lower().removeprefix("www.") if u and HOST.match(u) else ("(self)" if not u else "(other)")) for u in df["url"]]
    df["tokens"] = [tuple(set(re.findall(r"[a-z]{2,}", x.lower()))) for x in df["ctitle"]]; df["hit"] = df["points"] >= HIT
    df["lcomments"] = np.log1p(df["num_comments"]); return df


def top_words(tr):
    cnt = {}
    for s in tr["tokens"]:
        for w in s:
            if w not in STOP: cnt[w] = cnt.get(w, 0) + 1
    return [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:NWORDS]]


def domain_logit(tr, te, p0, past_only=True):
    """past-only domain log-odds against the base rate for tr (time order) and the full-tr rate for te; 0 for pooled 'other' domains."""
    n_tot = tr["domain"].value_counts(); cnt, hit = {}, {}; enc_tr = np.zeros(len(tr)); base = math.log(p0 / (1 - p0))
    order = np.lexsort((tr["objectID"].values, tr["created_at_i"].values)); dom = tr["domain"].values; y = tr["hit"].values
    for i in order:
        d = dom[i]
        if n_tot[d] >= MIN_DOM:
            n0, h0 = cnt.get(d, 0), hit.get(d, 0); p = (h0 + SMOOTH * p0) / (n0 + SMOOTH); enc_tr[i] = math.log(p / (1 - p)) - base
        cnt[d] = cnt.get(d, 0) + 1; hit[d] = hit.get(d, 0) + int(y[i])
    enc_te = np.array([math.log(p / (1 - p)) - base for p in ((hit.get(d, 0) + SMOOTH * p0) / (cnt.get(d, 0) + SMOOTH) if n_tot.get(d, 0) >= MIN_DOM else p0 for d in te["domain"])])
    return enc_tr, enc_te


def domain_logit_all(df, p0):
    """the leaky one: every story's domain rate from all months, own label included."""
    n = df["domain"].map(df["domain"].value_counts()); h = df.groupby("domain")["hit"].transform("sum"); p = (h + SMOOTH * p0) / (n + SMOOTH)
    return np.where(n >= MIN_DOM, np.log(p / (1 - p)) - math.log(p0 / (1 - p0)), 0.0)


def design(df, parts, words, dom):
    cols, names = [], []
    def add(n, v): names.append(n); cols.append(np.asarray(v, dtype=float))
    if "kind" in parts:
        for k in KINDS: add(k, df[k])
        add("has_url", df["has_url"])
    if "time" in parts:
        for h in range(24): add(f"hour_{h:02d}", df["hour"] == h)
        for w in range(7): add(f"weekday_{w}", df["weekday"] == w)
    if "title" in parts:
        add("question", df["q"]); add("nchar", df["nchar"]); add("nwords", df["nwords"]); add("digit", df["has_digit"])
        for w in words: add(f"w_{w}", [w in s for s in df["tokens"]])
    if "domain" in parts: add("dom_logit", dom)
    if "comments" in parts: add("log1p_comments", df["lcomments"])
    if "tags" in parts: add("year_tag", df["year_tag"]); add("media_tag", df["media_tag"])
    return np.column_stack(cols), names


def fit(X, y):
    n, k = X.shape; Xb = np.column_stack([np.ones(n), X]); b = np.zeros(k + 1); pen = np.r_[0.0, np.full(k, LAM)]
    for _ in range(100):
        p = 1 / (1 + np.exp(-Xb @ b)); g = Xb.T @ (y - p) - pen * b; H = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(pen); s = np.linalg.solve(H, g); b += s
        if np.abs(s).max() < 1e-13: break
    p = 1 / (1 + np.exp(-Xb @ b)); print("  kkt max |grad|/n =", np.abs(Xb.T @ (y - p) - pen * b).max() / n)
    return b


def predict(b, X):
    z = np.full(len(X), b[0])
    for j in range(X.shape[1]): z += X[:, j] * b[j + 1]        # column by column: identical rows get bit-identical scores (a matrix product does not guarantee that), so ties are real ties
    return 1 / (1 + np.exp(-z))


def order_of(p, ids): return np.lexsort((ids, p))        # ascending score, ties by id


def metrics(y, p, ids, p_train):
    n = len(y); npos = y.sum(); r = rankdata(p); auc = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (n - npos))
    o = np.argsort(-p, kind="stable"); ps = p[o]; ys = y[o]; tp = np.cumsum(ys); last = np.r_[ps[1:] != ps[:-1], True]; prec = tp[last] / (np.arange(n)[last] + 1); rec = tp[last] / npos
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec)); top = order_of(p, ids)[::-1][: n // 10]; lift = y[top].mean() / y.mean()
    brier = float(np.mean((p - y) ** 2)); b0 = float(np.mean((p_train - y) ** 2)); ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {"auc": float(auc), "ap": ap, "lift_top_decile": float(lift), "recall_top_decile": float(y[top].sum() / npos), "brier": brier, "brier_const": b0, "brier_skill": 1 - brier / b0, "logloss": ll, "mean_pred": float(p.mean()), "base_rate": float(y.mean())}


def main():
    R.mkdir(exist_ok=True); df = load(); S = {}; pull = json.load(open(R / "pull.json"))
    # ---- audit
    S["rows"] = len(df); S["months"] = df["month"].nunique(); S["first_story"] = pd.to_datetime(df["created_at_i"].min(), unit="s").strftime("%Y-%m-%d"); S["last_story"] = pd.to_datetime(df["created_at_i"].max(), unit="s").strftime("%Y-%m-%d")
    S["api_reported_rows"] = sum(f["reported_by_api"] for f in pull["files"].values()); S["api_requests"] = sum(f["requests"] for f in pull["files"].values()); S["window_splits"] = sum(f["splits"] for f in pull["files"].values())
    S["null_points"] = int(df["points"].isna().sum()); S["null_comments"] = int(df["num_comments"].isna().sum()); S["duplicate_ids"] = int(df["objectID"].duplicated().sum()); S["empty_titles"] = int((df["title"] == "").sum())
    df = df[df["points"].notna()].copy(); df["num_comments"] = df["num_comments"].fillna(0); df = derive(df); df["ym"] = df["month"]
    S["self_posts"] = int((~df["has_url"]).sum()); S["zero_point_stories"] = int((df["points"] <= 1).sum())
    first_seen = df.sort_values(["created_at_i", "objectID"]).groupby(["month", "url"]).cumcount(); rep = df["has_url"] & (first_seen.reindex(df.index) > 0)
    S["repeat_url_rows"] = int(rep.sum()); S["hit_rate_first_submission"] = float(df.loc[df["has_url"] & ~rep, "hit"].mean()); S["hit_rate_repeat_submission"] = float(df.loc[rep, "hit"].mean())
    df = df.drop(columns=["url", "title"]); df["day"] = df["created_at_i"] // 86400; dpm = df.groupby(["month", "day"]).size().reset_index(name="n"); med = dpm.groupby("month")["n"].median(); dpm["flag"] = dpm["n"] < 0.4 * dpm["month"].map(med)
    S["days_with_stories"] = len(dpm); S["days_expected"] = int(sum(pd.Period(m).days_in_month for m in df["month"].unique())); S["days_flagged_low"] = int(dpm["flag"].sum())
    mo = df.groupby("month").agg(stories=("hit", "size"), hits=("hit", "sum"), median_points=("points", "median"), mean_points=("points", "mean"), self_share=("has_url", lambda s: 1 - s.mean())).reset_index()
    mo["hit_rate"] = mo["hits"] / mo["stories"]; mo["median_per_day"] = mo["month"].map(med); mo["days_flagged"] = mo["month"].map(dpm.groupby("month")["flag"].sum()); mo.to_csv(R / "months.csv", index=False)
    # ---- heavy tail
    p = df["points"].sort_values(ascending=False, kind="stable").values; tot = p.sum(); n = len(p)
    for q in (50, 75, 90, 95, 99): S[f"points_p{q}"] = float(np.percentile(p, q))
    S["points_max"] = float(p[0]); S["points_mean"] = float(p.mean()); S["hit_rate"] = float((p >= HIT).mean()); S["hits"] = int((p >= HIT).sum())
    for pc in (1, 5, 10): S[f"share_points_top{pc}pct"] = float(p[: n * pc // 100].sum() / tot)
    S["share_stories_top_half_of_points"] = float((np.cumsum(p) < tot / 2).sum() + 1) / n
    ccdf = [{"threshold": t, "share_of_stories": float((p >= t).mean())} for t in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)]; pd.DataFrame(ccdf).to_csv(R / "ccdf.csv", index=False)
    cum = np.cumsum(p) / tot; pd.DataFrame([{"top_share_of_stories": f, "share_of_points": float(cum[max(int(round(n * f)) - 1, 0)])} for f in (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)]).to_csv(R / "lorenz.csv", index=False)
    # ---- split
    tr_mask = (df["month"] <= TRAIN_END).values; tr, te = df[tr_mask].reset_index(drop=True), df[~tr_mask].reset_index(drop=True); p0 = tr["hit"].mean()
    S["train_months"] = tr["month"].nunique(); S["test_months"] = te["month"].nunique(); S["train_rows"] = len(tr); S["test_rows"] = len(te); S["train_end"] = TRAIN_END
    S["train_hit_rate"] = float(p0); S["test_hit_rate"] = float(te["hit"].mean())
    # ---- what separates hits: hour / weekday / kind / title / tags / domain
    def by(col, labels, name):
        rows = []
        for v, lab in labels:
            r = rate_row(lab, df.loc[df[col] == v, "hit"]); r["rate_train"] = float(tr.loc[tr[col] == v, "hit"].mean()); r["rate_test"] = float(te.loc[te[col] == v, "hit"].mean()); rows.append(r)
        pd.DataFrame(rows).to_csv(R / name, index=False)
    by("hour", [(h, f"{h:02d}:00") for h in range(24)], "when_hour.csv"); by("weekday", list(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])), "when_weekday.csv")
    link = df["has_url"] & ~df[list(KINDS)].any(axis=1); selfp = ~df["has_url"] & ~df[list(KINDS)].any(axis=1); L = df["ctitle"].str.len()
    feats = [("Show HN", df["show"]), ("Ask HN", df["ask"]), ("Tell HN", df["tell"]), ("Launch HN", df["launch"]), ("plain link", link), ("plain self post", selfp), ("title has ?", df["q"]), ("no ? in title", ~df["q"]), ("title has a digit", df["has_digit"]), ("no digit", ~df["has_digit"]),
             ("title 1-30 chars", L <= 30), ("31-50", (L > 30) & (L <= 50)), ("51-70", (L > 50) & (L <= 70)), ("71+ chars", L > 70), ("tag (YYYY) added", df["year_tag"]), ("tag [pdf]/[video]..", df["media_tag"]), ("no moderator tag", ~df["year_tag"] & ~df["media_tag"])]
    pd.DataFrame([rate_row(l, df.loc[m, "hit"]) | {"group": g} for (l, m), g in zip(feats, ["kind"] * 6 + ["question"] * 2 + ["digit"] * 2 + ["length"] * 4 + ["tag"] * 3)]).to_csv(R / "features.csv", index=False)
    S["share_hits_with_year_tag"] = float(df.loc[df["hit"], "year_tag"].mean()); S["share_nonhits_with_year_tag"] = float(df.loc[~df["hit"], "year_tag"].mean())
    S["share_hits_with_media_tag"] = float(df.loc[df["hit"], "media_tag"].mean()); S["share_nonhits_with_media_tag"] = float(df.loc[~df["hit"], "media_tag"].mean())
    g = df[df["has_url"]].groupby("domain").agg(n=("hit", "size"), hits=("hit", "sum"), points=("points", "sum")).reset_index(); g["rate"] = g["hits"] / g["n"]; g[["lo", "hi"]] = [wilson(h, k) for h, k in zip(g["hits"], g["n"])]
    big = g[g["n"] >= 200]; S["domains_200plus"] = len(big); S["share_stories_in_200plus_domains"] = float(big["n"].sum() / df["has_url"].sum()); S["distinct_domains"] = len(g); S["domains_one_story"] = int((g["n"] == 1).sum())
    dom = pd.concat([big.sort_values(["rate", "domain"], ascending=[False, True]).head(12).assign(list="highest hit rate"), big.sort_values(["rate", "domain"]).head(8).assign(list="lowest hit rate"), g.sort_values(["hits", "domain"], ascending=[False, True]).head(10).assign(list="most hits")]); dom.to_csv(R / "domains.csv", index=False)
    # ---- model
    words = top_words(tr); dtr, dte = domain_logit(tr, te, p0); parts = {"M1 kind": ["kind"], "M2 + time": ["kind", "time"], "M3 + title": ["kind", "time", "title"], "M4 + domain": ["kind", "time", "title", "domain"]}
    out, coefs, preds = [], [], {}; ytr, yte = tr["hit"].values.astype(float), te["hit"].values.astype(float); ids = te["objectID"].values
    def run(name, desc, Xtr, ytrain, Xte, yte_, ids_, names, p_train_base):
        b = fit(Xtr, ytrain); pr = predict(b, Xte); m = metrics(yte_, pr, ids_, np.full(len(yte_), p_train_base)); out.append({"model": name, "what": desc, **m})
        coefs.extend({"model": name, "feature": f, "coef": c} for f, c in zip(["intercept"] + names, b)); return pr
    for name, pt in parts.items():
        Xtr, nm = design(tr, pt, words, dtr); Xte, _ = design(te, pt, words, dte); preds[name] = run(name, "honest, time split", Xtr, ytr, Xte, yte, ids, nm, p0)
    out.insert(0, {"model": "M0 constant", "what": "the training base rate for every story", **metrics(yte, np.full(len(te), p0), ids, np.full(len(te), p0))})
    # leaky variants
    for name, pt, desc in (("L1 + comments", ["kind", "time", "title", "domain", "comments"], "adds the comment count (known only afterwards)"), ("L2 + mod tags", ["kind", "time", "title", "domain", "tags"], "adds '(YYYY)' / '[pdf]' tags (added by moderators after a story takes off)")):
        a, nm = design(tr, pt, words, dtr); b_, _ = design(te, pt, words, dte); preds[name] = run(name, desc, a, ytr, b_, yte, ids, nm, p0)
    al = domain_logit_all(df, p0); a, nm = design(tr, ["kind", "time", "title", "domain"], words, al[tr_mask]); b_, _ = design(te, ["kind", "time", "title", "domain"], words, al[~tr_mask]); preds["L3 domain on all months"] = run("L3 domain on all months", "domain hit rate computed on train AND test stories, own label included", a, ytr, b_, yte, ids, nm, p0)
    rt = (df["objectID"] % 5 == 0).values; rtr, rte = df[~rt].reset_index(drop=True), df[rt].reset_index(drop=True); rp0 = rtr["hit"].mean(); a_, b_ = domain_logit(rtr, rte, rp0); rwords = top_words(rtr)
    a, nm = design(rtr, parts["M4 + domain"], rwords, a_); b, _ = design(rte, parts["M4 + domain"], rwords, b_); rr = run("L4 random split", "same model, 80/20 random split of all 27 months (trains on the future)", a, rtr["hit"].values.astype(float), b, rte["hit"].values.astype(float), rte["objectID"].values, nm, rp0)
    # boosted trees (honest features, fixed settings); predictions are stored for check.py
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
    pg = gb.predict_proba(Xte)[:, 1]; out.append({"model": "G1 boosted trees", "what": "HistGradientBoosting on the M4 features", **metrics(yte, pg, ids, np.full(len(yte), p0))})
    pd.DataFrame({"objectID": ids, "p": pg}).to_csv(D / "gbm_test_pred.csv", index=False, float_format="%.17g")
    pd.DataFrame(out).to_csv(R / "models.csv", index=False); pd.DataFrame(coefs).to_csv(R / "coefs.csv", index=False, float_format="%.17g"); json.dump({"words": words}, open(R / "words.json", "w"))
    # calibration of M4 on the test months, and by test month
    p4 = preds["M4 + domain"]; o = order_of(p4, ids); nte = len(o); rows = []
    for k in range(10):
        s = o[(nte * k) // 10: (nte * (k + 1)) // 10]; rows.append({"bin": k + 1, "n": len(s), "mean_pred": float(p4[s].mean()), "observed": float(yte[s].mean())})
    pd.DataFrame(rows).to_csv(R / "calibration.csv", index=False)
    rows = []
    for m_, idx in te.groupby("month").indices.items():
        yy, pp = yte[idx], p4[idx]; r = rankdata(pp); npos = yy.sum(); rows.append({"month": m_, "stories": len(idx), "base_rate": float(yy.mean()), "mean_pred": float(pp.mean()), "auc": float((r[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(idx) - npos)))})
    pd.DataFrame(rows).to_csv(R / "test_months.csv", index=False)
    known = te["domain"].map(tr["domain"].value_counts()).fillna(0) >= MIN_DOM
    S["test_share_self"] = float((~te["has_url"]).mean()); S["test_share_known_domain"] = float((known & te["has_url"]).mean()); S["test_share_other_domain"] = float((~known & te["has_url"]).mean())
    S["test_hit_rate_known_domain"] = float(te.loc[known & te["has_url"], "hit"].mean()); S["test_hit_rate_other_domain"] = float(te.loc[~known & te["has_url"], "hit"].mean()); S["test_hit_rate_self"] = float(te.loc[~te["has_url"], "hit"].mean())
    S["n_words"] = len(words); S["domains_in_model"] = int((tr["domain"].value_counts() >= MIN_DOM).sum())
    # ---- the live probe: how fast points arrive
    probe_tables(S)
    pd.DataFrame([{"key": k, "value": v} for k, v in S.items()]).to_csv(R / "summary.csv", index=False)
    print(pd.DataFrame(out)[["model", "auc", "ap", "lift_top_decile", "brier_skill"]]); print({k: S[k] for k in ("hit_rate", "share_points_top1pct", "train_hit_rate", "test_hit_rate")})


BUCKETS = [(0, 1, "under 1 h"), (1, 3, "1-3 h"), (3, 6, "3-6 h"), (6, 12, "6-12 h"), (12, 24, "12-24 h"), (24, 99, "over 24 h")]


def probe_tables(S):
    f = D / "probe.csv"
    if not f.exists(): return
    pr = pd.read_csv(f, keep_default_na=False, na_values=[""]); pr = pr[pr["points"].notna()]; last_snap = pr["snap"].max(); S["probe_snapshots"] = int(last_snap + 1); S["probe_rows"] = len(pr)
    first = pr.sort_values("snap").groupby("objectID").first(); last = pr.sort_values("snap").groupby("objectID").last(); n_snap = pr.groupby("objectID").size()
    S["probe_stories_seen"] = len(first); in0 = set(pr.loc[pr["snap"] == 0, "objectID"]); inl = set(pr.loc[pr["snap"] == last_snap, "objectID"]); S["probe_stories_in_first_snapshot"] = len(in0); S["probe_vanished"] = len(in0 - inl)
    j = first.join(last, lsuffix="_f", rsuffix="_l"); j["dt_h"] = (j["snap_t_l"] - j["snap_t_f"]) / 3600; j["age_h"] = (j["snap_t_f"] - j["created_at_i_f"]) / 3600; j = j[j["dt_h"] >= 1.0].copy(); j["gain"] = j["points_l"] - j["points_f"]; j["rate"] = j["gain"] / j["dt_h"]
    rows = []
    for lo, hi, lab in BUCKETS:
        s = j[(j["age_h"] >= lo) & (j["age_h"] < hi)]
        if len(s): rows.append({"age_at_first_sight": lab, "n": len(s), "median_points_first": float(s["points_f"].median()), "mean_points_first": float(s["points_f"].mean()), "mean_gain_per_hour": float(s["rate"].mean()), "share_gaining_any": float((s["gain"] > 0).mean()), "mean_points_last": float(s["points_l"].mean()), "share_100plus_last": float((s["points_l"] >= HIT).mean()), "n_established": int((s["points_f"] >= 50).sum()), "median_pct_per_hour_established": float((100 * s["rate"] / s["points_f"])[s["points_f"] >= 50].median()) if (s["points_f"] >= 50).any() else float("nan")})
    pd.DataFrame(rows).to_csv(R / "probe_age.csv", index=False); S["probe_window_hours_median"] = float(j["dt_h"].median()); S["probe_stories_used"] = len(j)
    c = j[(j["points_l"] >= 50) & (j["age_h"] < 12) & (n_snap.reindex(j.index) >= 6)]; c = c.assign(_id=c.index).sort_values(["points_l", "_id"], ascending=[False, True]); keep = list(c.index[:30]); S["probe_climbers"] = len(keep)
    tr_ = pr[pr["objectID"].isin(keep)].copy(); tr_["age_h"] = (tr_["snap_t"] - tr_["created_at_i"]) / 3600; tr_["story"] = tr_["objectID"].map({o: i + 1 for i, o in enumerate(keep)}); tr_[["story", "age_h", "points"]].sort_values(["story", "age_h"]).to_csv(R / "probe_traj.csv", index=False, float_format="%.6f")
    S["probe_start_utc"] = pd.to_datetime(pr["snap_t"].min(), unit="s").strftime("%Y-%m-%d %H:%M"); S["probe_end_utc"] = pd.to_datetime(pr["snap_t"].max(), unit="s").strftime("%Y-%m-%d %H:%M")


if __name__ == "__main__":
    main()
