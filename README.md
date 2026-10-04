# What makes a Hacker News story reach 100 points?

703,300 Hacker News stories from 27 whole months (March, July and September of 2018 to 2026), kept as counts and metadata. Questions:
- how concentrated are the points, and how many stories reach 100 or more (the stand-in for "the front page", which this API does not show);
- whether the hour and the weekday of submission, the kind of post (Show HN, Ask HN, Tell HN, Launch HN), the title (a question mark, its length, a number) or the domain separate the 100+ stories from the rest;
- how fast a story gains points (watched live for two hours);
- how well a model that knows only what is known at submission, trained on earlier months and tested on later ones, picks the 100+ stories, and whether it is calibrated;
- how much each leakage trap (the comment count, titles edited by moderators, a domain rate computed on all months, a random split) inflates the score.

The task follows GeeksforGeeks' "News Scraping and Analysis". Scraping news sites is not allowed here, so the stand-in is Hacker News through its public search API. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/hn-front-page/

## Data

The HN Search API run by Algolia (https://hn.algolia.com/api, `search_by_date`, tag `story`): public, no key, no login. It returns at most 1000 hits a query, so each month is cut into 6-hour windows (about 100 to 300 stories each; no window needed splitting). `download.py` makes 3,312 requests, one after another at about one a second (Algolia documents a limit of 10,000 an hour per IP) with a descriptive User-Agent; `hn.algolia.com` serves no robots.txt. Y Combinator's Terms of Use for the Hacker News *website* forbid scraping the website; this project never touches it, it reads only the public JSON API. Neither Y Combinator nor Algolia states a data licence, and the story texts belong to their authors, so the repo publishes **aggregates only**: no titles, no links, no authors (authors are never even stored), and the raw files (about 102 MB, id, time, points, comment count, title and link address, never the text of a linked page) stay in `data/`, which is not committed. Cite: Algolia, HN Search API; Y Combinator, Hacker News. Checksums are in `results/pull.json`.

```
./venv/bin/pip install pandas numpy scipy scikit-learn matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/stories_*.csv     (about an hour: 3,312 polite requests)
./venv/bin/python probe.py       # data/probe.csv         (2 hours: 12 snapshots; a different run gives a different slice of time)
./venv/bin/python analyze.py     # results/*              (a minute; peak memory about 3 GB)
./venv/bin/python check.py       # about a minute; plain Python, peak about 1.5 GB
./venv/bin/python charts.py
```

## Steps

1. **Download** every story of the 27 months (703,300 rows), then a live probe: every 10 minutes, 12 times, all stories of the last 30 hours, to see points arrive.
2. **Audit.** Rows against the API's own counts per window (703,300 reported, 703,300 kept), duplicate ids (0), missing points (0), missing comment counts (21), stories per day (0 of 828 days under 40% of their month's median), URLs submitted more than once in a month (62,198).
3. **The tail.** Percentiles of points, the share of all points held by the top 1%, 5% and 10% of stories, and the share of stories reaching each threshold.
4. **What separates the 100+ stories.** Hit rate (stories with 100 or more points) by UTC hour and weekday, post kind, title features, the moderator tags "(2019)" and "[pdf]", and domain, each with a Wilson 95% interval.
5. **A model that only knows the past.** Logistic regression (Newton's method, ridge penalty) and boosted trees on what is known at submission: hour, weekday, kind, link or self post, a question mark, length, a digit, 30 frequent title words and the domain's past hit rate (each training story sees only earlier stories, smoothed with 20 pseudo-stories; domains with fewer than 20 training stories are pooled). Trained on March 2018 to September 2022 (376,469 stories), tested on March 2023 to September 2026 (326,831): AUC, average precision, lift in the top decile, Brier skill against the training base rate, ten calibration groups, AUC by month. Four leaky variants (comment count, moderator tags, domain rate on all months, random split) are fitted the same way.
6. **The live probe.** For stories seen twice at least an hour apart: points gained, by age at first sight.
7. **Check.** `check.py` recomputes everything in plain Python (csv, math, urllib.parse and loops: no pandas, numpy, scipy or scikit-learn): the audit, the tail, every rate table, the title words, the domain encodings, every model metric, calibration group and monthly AUC (from the stored coefficients, after verifying that the coefficients satisfy the score equations of the penalised likelihood), the boosted trees' metrics (from their stored test predictions) and the probe tables: 2,418 numbers.
8. **Charts.**

## Results

- **Heavy tail.** The median story has 2 points, the 90th percentile 33, the 99th 339, the maximum 6,015. 5.0% of stories (35,248) reach 100 or more. The top 1% of stories hold 30% of all points, the top 5% 68%, the top 10% 83%; 2.5% of stories hold half of all points.
- **The base rate drifts.** By month it runs from 4.1% (March 2026) to 6.1% (September 2021); 5.2% in the training months, 4.8% in the test months.
- **Time of day matters little and not stably.** The hit rate by UTC hour stays within 4.6% (17:00) and 5.6% (11:00), and the pattern of the training months hardly predicts that of the test months (correlation of the 24 hourly rates: 0.10). **Weekends are easier**: Saturday 5.6%, Sunday 6.2% against 4.7% on Tuesday to Thursday, and that holds in the test months too (5.8% on Sunday against 4.5%). It is an association: weekends have fewer rival stories.
- **Post kinds.** Plain link posts 5.3%; **Show HN 3.4% and Ask HN 2.6% are below the average**; plain self posts 0.9%; Tell HN 9.6%; **Launch HN 51%** (n = 405; Y Combinator's own category, whose placement the API does not reveal, so its effect is not clearly organic).
- **Titles.** A question mark: 3.4% against 5.2% without. A digit: 5.7% against 4.9%. Shorter titles do better: 6.3% up to 30 characters, 4.3% above 70.
- **Domains.** 130,007 distinct domains, 88,405 of them with a single story; the 233 with 200 or more stories carry 46% of all link posts. Highest hit rates: openai.com 19%, krebsonsecurity.com 18%, apple.com 17%; lowest: youtu.be 0.1%, dev.to 0.3%. github.com has the most 100+ stories (2,335 of 40,168, 5.8%).
- **Resubmissions.** 62,198 stories are a later submission of a link already submitted in the same month; they reach 100+ more often than first submissions (6.2% against 5.0%).
- **Moderators edit titles after the fact.** A "(YYYY)" tag is on 7.1% of 100+ stories and 3.6% of the rest (hit rate of tagged stories 9.3%); Algolia keeps the current title, not the submitted one, so tags (and a number inside them) must stay out of the model.
- **Points settle within about a day (live probe).** On 2026-10-04 from 05:42 to 07:32 UTC, 873 stories were seen: a story first seen under an hour old gained a point within the next hour or two in 31% of cases, a story over 24 hours old in 4%. Stories with 50 or more points gained a median 7.4% of their points an hour at 3 to 6 hours old, 2.5% at 6 to 12, 0.7% at 12 to 24 and 0.1% beyond. The fastest climber went from 40 to 88 points in 110 minutes, at about 1.5 hours old. None of the 827 stories in the first snapshot had vanished from the index by the last.
- **At submission time, little can be told.** Trained on the past and tested on 12 later months, the logistic model reaches AUC 0.628, average precision 0.080 (the base rate is 0.048), and the 10% of stories it likes best hold 18.3% of the 100+ stories (lift 1.83); Brier skill against the training base rate is 1.1%. Boosted trees on the same features: AUC 0.636, lift 1.94. AUC by month runs from 0.608 to 0.643. Each block of features adds: kind only 0.540, plus time 0.548, plus title 0.593, plus domain 0.628.
- **Calibration.** Predicted and observed are within 0.9 percentage points in the lowest nine groups; the top group is predicted at 10.9% and observed at 8.8%. The model's average prediction (5.2%) is above the test base rate (4.8%) because the base rate fell and the model cannot see it (it is not recalibrated on the test months).
- **Domains seen before.** 49% of test stories come from a domain with 20 or more training stories (hit rate 4.1%), 45% from other domains (5.9%) and 5% are self posts (2.0%).
- **The leakage traps.** With the comment count the AUC jumps from 0.628 to **0.991** (average precision 0.87); with the moderator tags 0.631; with the domain's hit rate computed on all months, own story included, 0.670; with a random 80/20 split instead of a time split 0.657.

## Not done, and caveats

- **"Front page" is a points threshold.** The API has no front-page rank and no history of rank; 100+ points is only a proxy (a story can be on the front page with fewer, and 100+ stories may never have been on it).
- **Points are a snapshot** taken on 2026-10-04, not at a fixed age. Stories of late September 2026 are about four days old (the probe suggests they are nearly settled, not finished). Deleted, dead and flagged stories are not in the index, so they are missing from every count.
- **Three months a year are sampled** (March, July and September), not all stories; seasonal effects outside those months are unseen.
- **Titles are the current titles.** Moderators edit them after submission; the tags are cleaned and kept out of the honest model, but other edits (rewritten clickbait) cannot be undone.
- **Hours and weekdays are UTC**, and the hour pattern is weak and unstable; a hit rate by hour is the share of that hour's stories that reached 100+, and off-peak hours have fewer competing stories, so none of this is posting advice. Associations, not causes.
- **Domain = host name without "www."** Blogs on shared platforms count as separate domains (or "other"); a domain's past hit rate also reflects who submits from it.
- **The probe is one slice of time** (1:42 to 3:32 am US Eastern, a Sunday), when few stories climb fast; it cannot show a whole climb from submission to 100 points, and 23 climbers are drawn in the chart. Two hours say nothing about weekdays.
- **The boosted trees are not re-fitted by `check.py`** (their metrics are recomputed from the stored test predictions); the logistic fits are verified through their score equations rather than re-fitted. No text semantics (embeddings), authors, comment text or early-points features (points in the first hour, which a live system would have) were used.
- **Nothing raw is committed:** only aggregates; the data terms are as above.
