"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_tail.png, 02_when.png, 03_what.png, 04_velocity.png, 05_model.png"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
SU = pd.read_csv(R / "summary.csv").set_index("key")["value"]; LO = pd.read_csv(R / "lorenz.csv"); CC = pd.read_csv(R / "ccdf.csv"); MO = pd.read_csv(R / "months.csv"); HO = pd.read_csv(R / "when_hour.csv"); WD = pd.read_csv(R / "when_weekday.csv")
FE = pd.read_csv(R / "features.csv"); DO = pd.read_csv(R / "domains.csv"); MD = pd.read_csv(R / "models.csv").set_index("model"); CA = pd.read_csv(R / "calibration.csv"); TM = pd.read_csv(R / "test_months.csv"); PA = pd.read_csv(R / "probe_age.csv"); PT = pd.read_csv(R / "probe_traj.csv")
BASE = float(SU["hit_rate"]); TRAIN_END = SU["train_end"]


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def lorenz(ax, fs=10):
    x = 100 * LO["top_share_of_stories"]; y = 100 * LO["share_of_points"]; ax.plot(x, y, color=BLUE, linewidth=2.8, marker="o", markersize=4.5)
    xs = np.logspace(-1, 2, 60); ax.plot(xs, xs, color=GRAY, linestyle="--", linewidth=1.2); ax.text(11, 36, "dashed line:\nevery story holds\nthe same points", color=GRAY, fontsize=fs - 1, ha="left", va="top")
    for f, dx, dy in ((1, 0.35, -7), (10, 0.6, -9)):
        v = float(LO.loc[LO["top_share_of_stories"] == f / 100, "share_of_points"].iloc[0]) * 100; ax.scatter([f], [v], s=60, color=ORANGE, zorder=4); ax.annotate(f"top {f}% of stories\nhold {v:.0f}% of the points", (f, v), (f * 1.5, v - 12 if f == 1 else v - 24), color=INK, fontsize=fs, arrowprops=dict(arrowstyle="-", color=DIM))
    ax.set_xscale("log"); ax.set_xlim(0.1, 100); ax.set_ylim(0, 105); ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%"]); ax.set_xlabel("stories, most-voted first (share of all stories, log scale)"); ax.set_ylabel("share of all points held (%)")


def leaks(ax, fs=10):
    names = [("M4 + domain", "honest model (train on the past)", BLUE), ("L2 + mod tags", "+ moderator tags '(2019)' '[pdf]'", ORANGE), ("L4 random split", "random split (trains on the future)", ORANGE),
             ("L3 domain on all months", "domain rate from all months", ORANGE), ("L1 + comments", "+ comment count", ORANGE)]
    y = np.arange(len(names))[::-1]; v = [MD.loc[k, "auc"] for k, _, _ in names]; ax.barh(y, v, color=[c for _, _, c in names], height=0.62)
    for yi, vi in zip(y, v): ax.text(vi + 0.01, yi, f"{vi:.3f}", va="center", fontsize=fs, color=INK)
    ax.axvline(0.5, color=DIM, linewidth=1, linestyle=":"); ax.set_ylim(-0.9, len(names) - 0.4); ax.text(0.5, -0.78, "coin flip", color=DIM, fontsize=fs - 1.5, ha="center")
    ax.set_yticks(y); ax.set_yticklabels([n for _, n, _ in names], fontsize=fs); ax.set_xlim(0, 1.12); ax.set_xlabel("AUC on the 12 test months (1 = perfect, 0.5 = guessing)"); ax.grid(axis="y", visible=False)


def tail(axes):
    ax = axes[0]; ax.plot(CC["threshold"], 100 * CC["share_of_stories"], color=BLUE, linewidth=2.6, marker="o", markersize=4.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axvline(100, color=ORANGE, linestyle="--", linewidth=1.3)
    ax.annotate(f"{100 * BASE:.1f}% reach 100+", (100, 100 * BASE), (140, 22), color=INK, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=DIM))
    ax.set_xlabel("points (log scale)"); ax.set_ylabel("share of stories with at least this many (%, log)"); ax.set_title(f"A heavy tail: the median story has {int(float(SU['points_p50']))} points", fontsize=12)
    ax = axes[1]; x = np.arange(len(MO)); ax.bar(x, 100 * MO["hit_rate"], color=[BLUE if m <= TRAIN_END else GREEN for m in MO["month"]], width=0.75)
    ax.axhline(100 * BASE, color=ORANGE, linestyle="--", linewidth=1.2); ax.set_xticks(x[::2]); ax.set_xticklabels([m[2:] for m in MO["month"]][::2], rotation=60, fontsize=8, ha="right")
    ax.set_ylabel("stories reaching 100+ (%)"); ax.set_ylim(0, 7.5); ax.grid(axis="x", visible=False); ax.set_title(f"The base rate drifts: {100 * MO['hit_rate'].min():.1f}% to {100 * MO['hit_rate'].max():.1f}% by month", fontsize=12)
    ax.text(0.02, 0.96, "blue: training months, green: test months", transform=ax.transAxes, fontsize=8.5, color=DIM, va="top")


def when(axes):
    ax = axes[0]; ax.bar(HO.index, 100 * HO["rate"], color=BLUE, width=0.78, yerr=[100 * (HO["rate"] - HO["lo"]), 100 * (HO["hi"] - HO["rate"])], error_kw=dict(ecolor=DIM, elinewidth=0.9, capsize=0))
    ax.axhline(100 * BASE, color=ORANGE, linestyle="--", linewidth=1.2); ax.text(23.4, 100 * BASE + 0.12, f"all stories {100 * BASE:.1f}%", color=ORANGE, fontsize=8.5, ha="right", va="bottom")
    ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)]); ax.set_xlabel("hour submitted (UTC)"); ax.set_ylabel("stories reaching 100+ (%)"); ax.set_ylim(0, 7); ax.grid(axis="x", visible=False); ax.set_title(f"By hour: a narrow band, {100 * HO['rate'].min():.1f}% to {100 * HO['rate'].max():.1f}%", fontsize=12)
    ax = axes[1]; ax.bar(WD.index, 100 * WD["rate"], color=[GREEN if d in ("Sat", "Sun") else BLUE for d in WD["label"]], width=0.7, yerr=[100 * (WD["rate"] - WD["lo"]), 100 * (WD["hi"] - WD["rate"])], error_kw=dict(ecolor=DIM, elinewidth=0.9, capsize=0))
    for i, r in WD.iterrows(): ax.text(i, 100 * r["hi"] + 0.12, f"{100 * r['rate']:.1f}", ha="center", fontsize=9, color=INK)
    ax.axhline(100 * BASE, color=ORANGE, linestyle="--", linewidth=1.2); ax.set_xticks(WD.index); ax.set_xticklabels(WD["label"]); ax.set_ylim(0, 7.5); ax.set_ylabel("stories reaching 100+ (%)"); ax.grid(axis="x", visible=False); ax.set_title("By weekday (UTC): weekends are easier", fontsize=12)


def what(axes):
    ax = axes[0]; keep = ["Tell HN", "plain link", "Show HN", "Ask HN", "plain self post", "no ? in title", "title has ?", "no digit", "title has a digit", "title 1-30 chars", "31-50", "51-70", "71+ chars", "tag (YYYY) added", "tag [pdf]/[video].."]
    d = FE[FE["label"].isin(keep)].set_index("label").loc[keep]; y = np.arange(len(d))[::-1]; col = [BLUE if g in ("kind",) else GREEN if g in ("question", "digit") else GRAY if g == "length" else ORANGE for g in d["group"]]
    ax.barh(y, 100 * d["rate"], color=col, height=0.66, xerr=[100 * (d["rate"] - d["lo"]), 100 * (d["hi"] - d["rate"])], error_kw=dict(ecolor=DIM, elinewidth=0.9))
    for yi, (lab, r) in zip(y, d.iterrows()): ax.text(100 * r["hi"] + 0.25, yi, f"{100 * r['rate']:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.axvline(100 * BASE, color=ORANGE, linestyle="--", linewidth=1.2); ax.set_yticks(y); ax.set_yticklabels([f"{l}  (n={int(n):,})" for l, n in zip(d.index, d["n"])], fontsize=8); ax.set_xlim(0, 12.5); ax.set_xlabel("stories reaching 100+ (%)"); ax.grid(axis="y", visible=False)
    l = FE[FE["label"] == "Launch HN"].iloc[0]; ax.set_ylim(-1.2, len(d) - 0.4); ax.text(12.4, -1.0, f"Launch HN (YC's own posts, n={int(l['n'])}): {100 * l['rate']:.0f}%, off scale", fontsize=8, color=DIM, ha="right"); ax.set_title("Title and kind of story", fontsize=12)
    ax = axes[1]; d = DO[DO["list"] == "highest hit rate"].head(10).iloc[::-1]; y = np.arange(len(d)); ax.barh(y, 100 * d["rate"], color=BLUE, height=0.66, xerr=[100 * (d["rate"] - d["lo"]), 100 * (d["hi"] - d["rate"])], error_kw=dict(ecolor=DIM, elinewidth=0.9))
    for yi, (_, r) in zip(y, d.iterrows()): ax.text(100 * r["hi"] + 0.4, yi, f"{100 * r['rate']:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.axvline(100 * BASE, color=ORANGE, linestyle="--", linewidth=1.2); ax.set_yticks(y); ax.set_yticklabels([f"{dm}  ({int(n)})" for dm, n in zip(d["domain"], d["n"])], fontsize=8); ax.set_xlim(0, 28); ax.set_xlabel("stories reaching 100+ (%)"); ax.grid(axis="y", visible=False); ax.set_title("Highest hit rate by domain (n of 200+)", fontsize=12)


def velocity(axes):
    ax = axes[0]
    for s, g in PT.groupby("story"): ax.plot(g["age_h"], g["points"], color=BLUE, linewidth=1.3, alpha=0.75)
    ax.set_yscale("log"); ax.set_yticks([40, 60, 100, 200, 400]); ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.minorticks_off(); ax.set_xlabel("age of the story (hours since submission)"); ax.set_ylabel("points (log scale)"); ax.set_title(f"{PT['story'].nunique()} climbers watched for 2 hours", fontsize=12)
    ax = axes[1]; x = np.arange(len(PA)); ax.bar(x, 100 * PA["share_gaining_any"], color=BLUE, width=0.65)
    for xi, (_, r) in zip(x, PA.iterrows()): ax.text(xi, 100 * r["share_gaining_any"] + 1, f"{100 * r['share_gaining_any']:.0f}%\nn={int(r['n'])}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(PA["age_at_first_sight"], fontsize=8.5); ax.set_ylim(0, 50); ax.set_xlabel("age when first seen by the probe"); ax.set_ylabel("stories that gained a point in ~2 h (%)"); ax.grid(axis="x", visible=False); ax.set_title("Points stop arriving within a day", fontsize=12)


def model(axes):
    ax = axes[0]; ax.plot([0, 12], [0, 12], color=GRAY, linestyle="--", linewidth=1.2); ax.plot(100 * CA["mean_pred"], 100 * CA["observed"], color=BLUE, linewidth=2.4, marker="o", markersize=6)
    ax.set_xlim(0, 12); ax.set_ylim(0, 12); ax.set_xlabel("predicted chance of 100+ (%), ten equal groups of test stories"); ax.set_ylabel("share that reached 100+ (%)"); ax.set_title("Calibration on the test months", fontsize=12)
    ax.text(0.5, 11.2, "on the line = honest probabilities", color=DIM, fontsize=8.5)
    ax = axes[1]; x = np.arange(len(TM)); ax.plot(x, 100 * TM["base_rate"], color=BLUE, linewidth=2.4, marker="o", label="share that reached 100+"); ax.plot(x, 100 * TM["mean_pred"], color=ORANGE, linewidth=2.2, linestyle="--", marker="s", markersize=4.5, label="model's average prediction")
    ax.set_xticks(x); ax.set_xticklabels([m[2:] for m in TM["month"]], rotation=60, fontsize=8, ha="right"); ax.set_ylim(0, 7); ax.set_ylabel("%"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="lower left"); ax.grid(axis="x", visible=False); ax.set_title("It cannot see the base rate fall", fontsize=12)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1])
    lorenz(a, 11); a.set_title("The points: a few stories hold most of them", fontsize=14); leaks(b, 10.5); b.set_title("Predicting 100+ at submission: honest vs leaky", fontsize=14)
    fig.suptitle(f"1% of Hacker News stories hold {100 * float(SU['share_points_top1pct']):.0f}% of the points; the honest guess at submission time is only AUC {MD.loc['M4 + domain', 'auc']:.2f}", x=0.01, ha="left", fontsize=19, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    for name, fn, h in (("01_tail.png", tail, 3.9), ("02_when.png", when, 3.8), ("03_what.png", what, 4.3), ("04_velocity.png", velocity, 3.9), ("05_model.png", model, 3.9)):
        fig, axes = plt.subplots(1, 2, figsize=(10, h)); fn(axes); save(fig, name)


if __name__ == "__main__":
    main()
