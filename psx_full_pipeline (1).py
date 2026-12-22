"""
Group members: M.Usama Hakeem, Syed Osama Habib Gilani, Hadeeqa Shafqat
Machine Learning-Based Prediction of Financial Market Volatility and Macroeconomic Risk in Pakistan
"""
import sys
import time
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib

SHOW = "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")                       
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve, confusion_matrix,
                             balanced_accuracy_score, matthews_corrcoef)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- paths / config
BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "psx_stocks_with_economics.csv"
DATA_FILE = BASE_DIR / "psx_refined_dataset.csv"
OUT_DIR = BASE_DIR / "outputs"
RES_DIR = OUT_DIR / "results"
GR = {k: OUT_DIR / "graphs" / k for k in ("eda", "part1", "part2")}
for p in [RES_DIR] + list(GR.values()):
    p.mkdir(parents=True, exist_ok=True)

MACRO = ["inflation_rate", "interest_rate", "exchange_rate_usd", "oil_price_brent_usd", "gold_price_pkr_10g",
         "foreign_reserves_usd_billion", "real_interest_rate", "economic_stress_index"]
HORIZONS = {"1w": 5, "2w": 10, "4w": 20, "8w": 40}          # Part 1 horizons, trading days
SCHEMES = ["xs_q25", "xs_q20"]                                # Part 1 label definitions (top vs bottom 25% / 20%)
CUT = pd.Timestamp("2024-07-01")                              # Part 1 test start
VAL_CUT = pd.Timestamp("2023-07-01")                          # Part 1 validation start
ELEV = 120                                                    # Part 2: stress index above this = "elevated risk"
P2_START = "2021-06"                                          # Part 2: first walk-forward test month
P2_H = (1, 3, 6)                                              # Part 2 horizons, months ahead
MIN_TRAIN_MONTHS = 12

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10})
C_LR, C_RF, C_GB, C_BASE = "#2a6fbb", "#2e9d5b", "#d9822b", "#7d7d7d"
C_RISK = "#b03030"


def log(msg):
    print(msg, flush=True)


def save_fig(fig, kind, name):
    path = GR[kind] / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if not SHOW:
        plt.close(fig)
    log("  graph: " + kind + "/" + name)


def heat(ax, mat, xl, yl, cmap="YlGnBu", vmin=None, vmax=None, fmt="%.2f", title=None):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xl)))
    ax.set_yticks(range(len(yl)))
    ax.set_xticklabels(xl, rotation=30, ha="right")
    ax.set_yticklabels(yl)
    lo, hi = np.nanmin(mat), np.nanmax(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt % v, ha="center", va="center", fontsize=8,
                        color="white" if (v - lo) / (hi - lo + 1e-9) > .6 else "black")
    ax.grid(False)
    if title:
        ax.set_title(title)
    return im


def grouped_bars(ax, labels, series, colors, title, ylim=(0, 1.05), fmt="%.2f", fs=6.5):
    """series: dict name -> list of values (one per label)."""
    n = len(series)
    w = .8 / n
    x = np.arange(len(labels))
    for k, (nm, v) in enumerate(series.items()):
        b = ax.bar(x + (k - (n - 1) / 2) * w, v, w, label=nm, color=colors[k % len(colors)])
        for r_, val in zip(b, v):
            ax.text(r_.get_x() + r_.get_width() / 2, val + .01, fmt % val, ha="center", va="bottom", fontsize=fs, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(*ylim)
    ax.set_title(title)


def table_fig(df, title, name, kind, widths=None):
    fig, ax = plt.subplots(figsize=(13, 1.6 + .34 * len(df)))
    ax.axis("off")
    tb = ax.table(cellText=df.values, colLabels=list(df.columns), loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.3)
    for (r_, c_), cell in tb.get_celld().items():
        if r_ == 0:
            cell.set_facecolor("#dbe7f5")
            cell.set_text_props(weight="bold")
    ax.set_title(title)
    save_fig(fig, kind, name)


# =============================================================================================
# 0.  PRE-PROCESSING  (raw -> refined)
# =============================================================================================
def preprocess_raw():
    """Repair price glitches, bound outliers, engineer past-only features and forward-volatility targets."""
    raw = pd.read_csv(RAW_FILE, parse_dates=["date"])
    n_raw = len(raw)
    report = {"raw_rows": n_raw, "raw_stocks": raw.symbol.nunique(), "duplicates": int(raw.duplicated(["symbol", "date"]).sum()),
              "missing_cells": int(raw[["open", "high", "low", "close", "volume"]].isna().sum().sum())}
    df = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
    # raw return outliers (before any repair)
    raw_ret = df.groupby("symbol").close.pct_change() * 100
    report["raw_abs_ret_gt_12pct"] = int((raw_ret.abs() > 12).sum())
    report["raw_abs_ret_gt_50pct"] = int((raw_ret.abs() > 50).sum())
    report["raw_max_abs_ret_pct"] = float(raw_ret.abs().max())

    # 1) price glitches: a price more than 30% away from its centred 11-day median is a data error
    for s, g in df.groupby("symbol"):
        med = g.close.rolling(11, center=True, min_periods=3).median()
        bad = (g.close / med - 1).abs() > 0.30
        idx = g.index[bad]
        for c in ["open", "high", "low", "close"]:
            df.loc[idx, c] = np.nan
    df["bad_price"] = df.close.isna()
    report["glitch_prices_repaired"] = int(df.bad_price.sum())
    for c in ["open", "high", "low", "close"]:
        df[c] = df.groupby("symbol")[c].transform(lambda x: x.interpolate(limit_direction="both"))
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df.volume.astype(float)
    df["volume"] = df.groupby("symbol").volume.transform(lambda x: x.clip(upper=x.quantile(.995)))   # volume spikes
    g = df.groupby("symbol")
    df["ret"] = g.close.pct_change() * 100
    report["remaining_abs_ret_gt_12pct_clipped"] = int((df.ret.abs() > 12).sum())
    df["ret"] = df.ret.clip(-12, 12)                                      # bound the remaining extremes (not deleted)

    # 2) past-only features
    g = df.groupby("symbol")
    for k in [1, 2, 3, 5]:
        df["ret_lag" + str(k)] = g.ret.shift(k)
    df["absret"] = df.ret.abs()
    for w in [5, 10, 20, 40]:
        df["rv_" + str(w)] = g.ret.transform(lambda x, w=w: x.rolling(w).std())
        df["mom_" + str(w)] = g.close.pct_change(w) * 100
    df["rv_ratio_5_20"] = df.rv_5 / df.rv_20
    df["rv_ratio_20_40"] = df.rv_20 / df.rv_40
    df["range_pct"] = (df.high - df.low) / df.close * 100
    df["range_ma10"] = g.range_pct.transform(lambda x: x.rolling(10).mean())
    df["vol_z"] = g.volume.transform(lambda x: (x - x.rolling(20).mean()) / x.rolling(20).std())
    df["ma7_ratio"] = g.close.transform(lambda x: x / x.rolling(7).mean() - 1)
    df["ma30_ratio"] = g.close.transform(lambda x: x / x.rolling(30).mean() - 1)
    df["ma90_ratio"] = g.close.transform(lambda x: x / x.rolling(90).mean() - 1)
    df["dd_252"] = g.close.transform(lambda x: x / x.rolling(252, min_periods=60).max() - 1) * 100
    df["neg_ret_frac10"] = g.ret.transform(lambda x: (x < 0).rolling(10).mean())
    for m in ["inflation_rate", "interest_rate", "exchange_rate_usd", "oil_price_brent_usd", "gold_price_pkr_10g",
              "foreign_reserves_usd_billion", "real_interest_rate", "economic_stress_index"]:
        df[m + "_chg20"] = g[m].pct_change(20) * 100 if m != "real_interest_rate" else g[m].diff(20)
    feat = [c for c in df.columns if c.startswith(("ret_lag", "rv_", "mom_", "range_", "vol_z", "ma7_", "ma30_", "ma90_",
                                                   "dd_", "neg_"))] + ["absret"]
    feat += ["inflation_rate", "interest_rate", "exchange_rate_usd", "oil_price_brent_usd", "real_interest_rate",
             "economic_stress_index"] + [c for c in df.columns if c.endswith("_chg20")]
    feat = list(dict.fromkeys(feat))
    sec = pd.get_dummies(df.sector, prefix="sec", dtype=int)
    df = pd.concat([df, sec], axis=1)
    feat += list(sec.columns)

    # 3) forward realised volatility targets (what Part 1 predicts)
    g = df.groupby("symbol")
    for k, h in HORIZONS.items():
        df["fwd_vol_" + k] = g.ret.transform(lambda x, h=h: x[::-1].rolling(h).std()[::-1].shift(-1))
    out = df.copy()
    for k, h in HORIZONS.items():              # simple "above own median" label (kept for reference, not used by Part 1)
        d = df.dropna(subset=feat + ["fwd_vol_" + k])
        tr = d[d.date < CUT - pd.Timedelta(days=int(h * 1.5) + 1)]
        thr = tr.groupby("symbol")["fwd_vol_" + k].median()
        out["high_vol_" + k] = np.where(out["fwd_vol_" + k].notna(),
                                        (out["fwd_vol_" + k] > out.symbol.map(thr)).astype(float), np.nan)
    keep = (["date", "symbol", "sector", "open", "high", "low", "close", "volume", "bad_price", "ret"] + feat +
            ["fwd_vol_" + k for k in HORIZONS] + ["high_vol_" + k for k in HORIZONS])
    out = out[keep].dropna(subset=feat)
    # raw macro levels needed by Part 2
    lv = raw.groupby("date")[["gold_price_pkr_10g", "foreign_reserves_usd_billion"]].first()
    out = out.merge(lv, left_on="date", right_index=True, how="left")
    report["refined_rows"] = len(out)
    report["rows_dropped_warmup"] = n_raw - len(out)
    return out, report


def get_data(skip_preprocess=False):
    if RAW_FILE.exists() and not skip_preprocess:
        log("Pre-processing raw data ...")
        t0 = time.time()
        d, rep = preprocess_raw()
        d.to_csv(DATA_FILE, index=False)
        pd.Series(rep).to_csv(RES_DIR / "preprocessing_report.csv", header=["value"])
        log("  " + ", ".join(k + "=" + str(round(v, 2) if isinstance(v, float) else v) for k, v in rep.items()))
        log("  refined dataset saved: " + DATA_FILE.name + " (" + str(round(time.time() - t0)) + " s)")
    elif not DATA_FILE.exists():
        sys.exit("ERROR: need psx_stocks_with_economics.csv or psx_refined_dataset.csv next to this script.")
    d = pd.read_csv(DATA_FILE, parse_dates=["date"])
    miss = [c for c in ("gold_price_pkr_10g", "foreign_reserves_usd_billion") if c not in d.columns]
    if miss and RAW_FILE.exists():
        lv = pd.read_csv(RAW_FILE, parse_dates=["date"]).groupby("date")[miss].first()
        d = d.merge(lv, left_on="date", right_index=True, how="left")
    return d.sort_values(["symbol", "date"]).reset_index(drop=True)


# =============================================================================================
# 1.  PRE-PROCESSING TABLE + EDA  (2 graphs)
# =============================================================================================
def preprocessing_table(ref):
    """Crucial pre-processing facts as a table (uses the raw-file report when the raw csv is available)."""
    rep_file = RES_DIR / "preprocessing_report.csv"
    rows = []
    if rep_file.exists():
        r = pd.read_csv(rep_file, index_col=0).value
        rows += [("Raw rows / stocks", "%d / %d" % (r.raw_rows, r.raw_stocks), "Starting point"),
                 ("Duplicate (stock, date) rows", str(int(r.duplicates)), "Checked, none to drop" if r.duplicates == 0 else "Dropped"),
                 ("Missing OHLCV cells", str(int(r.missing_cells)), "Interpolated within each stock"),
                 ("Raw daily moves above 12%", str(int(r.raw_abs_ret_gt_12pct)), "Mostly data errors"),
                 ("Raw largest daily move", "%.0f%%" % r.raw_max_abs_ret_pct, "Impossible for a daily move: glitch"),
                 ("Glitch prices repaired", str(int(r.glitch_prices_repaired)), ">30% from 11-day median -> interpolated"),
                 ("Warm-up rows dropped", str(int(r.rows_dropped_warmup)), "Rolling windows need history")]
    clipped = int((ref.ret.abs() >= 11.999).sum())
    rows += [("Refined rows / stocks / sectors", "%d / %d / %d" % (len(ref), ref.symbol.nunique(), ref.sector.nunique()), "Modelling dataset"),
             ("Date range", "%s to %s" % (ref.date.min().date(), ref.date.max().date()), "Daily trading data"),
             ("Glitch prices repaired (flag bad_price)", str(int(ref.bad_price.sum())), "Interpolated, not deleted"),
             ("Returns bounded at +/-12%", str(clipped), "Extremes capped, rows kept"),
             ("Volume spikes", "winsorised at 99.5th pct", "Per stock"),
             ("Missing values left in features", str(int(ref[[c for c in ref.columns if not c.startswith(("fwd_vol", "high_vol"))]].isna().sum().sum())), "Feature columns are complete (only future targets are blank at the end)"),
             ("Features engineered", "%d columns" % ref.shape[1], "Lags, rolling vol, momentum, ranges, macro changes"),
             ("Targets built", "forward volatility 1w/2w/4w/8w", "Past-only features, no look-ahead")]
    t = pd.DataFrame(rows, columns=["Pre-processing step", "What was found / done", "Treatment"])
    t.to_csv(RES_DIR / "preprocessing_table.csv", index=False)
    log("\n" + "-" * 78 + "\nPRE-PROCESSING SUMMARY\n" + "-" * 78 + "\n" + t.to_string(index=False))
    fig, ax = plt.subplots(figsize=(13, 1.2 + .38 * len(t)))
    ax.axis("off")
    tb = ax.table(cellText=t.values, colLabels=list(t.columns), loc="center", cellLoc="left", colWidths=[.34, .30, .36])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.35)
    for (r_, c_), cell in tb.get_celld().items():
        if r_ == 0:
            cell.set_facecolor("#dbe7f5")
            cell.set_text_props(weight="bold")
    ax.set_title("Data pre-processing: what was found and what was done")
    save_fig(fig, "eda", "table_preprocessing.png")


def run_eda(ref):
    log("\n" + "=" * 78 + "\nEDA - exploratory data analysis\n" + "=" * 78)
    preprocessing_table(ref)
    rr = ref.ret.dropna()
    lags = range(1, 31)
    acf = np.mean([[x.abs().autocorr(l) for l in lags] for _, x in ref.groupby("symbol").ret if len(x) > 100], axis=0)
    mkt = ref.groupby("date").rv_20.mean()
    s_ = ref[["rv_20", "fwd_vol_4w"]].dropna().sample(30000, random_state=1)
    rho = s_.corr(method="spearman").iloc[0, 1]

    # EDA graph 1: distribution of daily returns
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(rr, bins=100, color=C_LR, alpha=.85)
    ax.axvline(rr.mean(), color=C_RISK, ls="--", label="mean %.2f%%" % rr.mean())
    ax.set_title("Distribution of daily stock returns (%)")
    ax.set_xlabel("daily return (%)")
    ax.set_ylabel("frequency")
    ax.legend()
    save_fig(fig, "eda", "eda1_return_distribution.png")

    # EDA graph 3: sector-wise volatility
    sv = ref.groupby("sector").rv_20.mean().sort_values()
    order = list(sv.index)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].barh(order, sv.values, color=C_RF)
    for i_, v_ in enumerate(sv.values):
        axes[0].text(v_ + .02, i_, "%.2f" % v_, va="center", fontsize=8)
    axes[0].set_title("Average volatility by sector (20-day std of returns)")
    axes[0].set_xlabel("volatility")
    axes[1].boxplot([ref[ref.sector == q].rv_20.dropna().values for q in order], vert=False, showfliers=False)
    axes[1].set_yticks(range(1, len(order) + 1))
    axes[1].set_yticklabels(order)
    axes[1].set_title("Spread of volatility within each sector")
    axes[1].set_xlabel("volatility")
    save_fig(fig, "eda", "eda3_sector_volatility.png")

    # EDA graph 4: macroeconomic indicators overview
    mc = [c for c in MACRO if c in ref.columns]
    mon = ref.groupby(ref.date.dt.to_period("M"))[mc].first()
    xm = mon.index.to_timestamp()
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.5), sharex=True)
    for ax, c in zip(axes.ravel(), mc):
        ax.plot(xm, mon[c], color=C_RISK if c == "economic_stress_index" else C_LR, lw=1.8)
        if c == "economic_stress_index":
            ax.axhline(ELEV, color="k", ls="--", lw=.8)
        ax.set_title(c.replace("_", " "), fontsize=9)
    fig.suptitle("Macroeconomic indicators of Pakistan, full timeline (monthly)", y=1.01)
    save_fig(fig, "eda", "eda4_macroeconomic_indicators.png")

    # EDA graph 5: Pearson correlation
    cols = ["ret", "rv_5", "rv_20", "rv_40", "mom_20", "range_pct", "vol_z", "dd_252", "inflation_rate", "interest_rate",
            "exchange_rate_usd", "oil_price_brent_usd", "economic_stress_index", "fwd_vol_4w"]
    cm = ref[cols].dropna().sample(min(40000, len(ref)), random_state=1).corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = heat(ax, cm.values, cols, cols, cmap="RdBu_r", vmin=-1, vmax=1, fmt="%.2f",
              title="Pearson correlation of key volatility and macroeconomic variables")
    fig.colorbar(im, ax=ax, fraction=.04)
    save_fig(fig, "eda", "eda5_pearson_correlation.png")

    # EDA graph 2: full timeline - which periods were volatile / calm, and how that relates to macro stress
    st = ref.groupby("date").economic_stress_index.first()
    hi_th, lo_th = mkt.quantile(.75), mkt.quantile(.25)
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(mkt.index, mkt.values, color="#222222", lw=1)
    top = mkt.max() * 1.05
    ax0.fill_between(mkt.index, 0, top, where=(mkt >= hi_th).values, color=C_RISK, alpha=.25, label="High-volatility period (top 25% of days)")
    ax0.fill_between(mkt.index, 0, top, where=(mkt <= lo_th).values, color=C_RF, alpha=.25, label="Calm period (bottom 25% of days)")
    ax0.axhline(hi_th, color=C_RISK, ls="--", lw=.8)
    ax0.axhline(lo_th, color=C_RF, ls="--", lw=.8)
    ax0.set_ylim(0, top)
    ax0.set_xlim(mkt.index.min(), mkt.index.max())
    ax0.set_ylabel("market volatility")
    ax0.set_title("PSX market volatility, full timeline (%s to %s): red = volatile periods, green = calm periods" % (mkt.index.min().date(), mkt.index.max().date()))
    ax0.legend(loc="upper left", fontsize=8)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(st.index, st.values, color=C_RISK)
    ax1.axhline(ELEV, color="k", ls="--", lw=.9, label="elevated-risk threshold (%d)" % ELEV)
    ax1.set_title("Economic stress index, full timeline")
    ax1.legend(fontsize=8)
    ax2 = fig.add_subplot(gs[1, 1])
    mm = pd.DataFrame({"vol": mkt.groupby(mkt.index.to_period("M")).mean(), "stress": st.groupby(st.index.to_period("M")).mean()}).dropna()
    rho2 = mm.corr(method="spearman").iloc[0, 1]
    ax2.scatter(mm.stress, mm.vol, color=C_LR, s=22)
    k = np.polyfit(mm.stress, mm.vol, 1)
    xx = np.linspace(mm.stress.min(), mm.stress.max(), 50)
    ax2.plot(xx, k[0] * xx + k[1], color=C_RISK)
    ax2.set_xlabel("economic stress index (monthly)")
    ax2.set_ylabel("market volatility (monthly)")
    ax2.set_title("Relationship: volatility vs macro stress (Spearman %.2f)" % rho2)
    save_fig(fig, "eda", "eda2_volatility_periods_and_macro_stress.png")

    # volatility regime table by year
    yr = pd.DataFrame({"mkt": mkt})
    yr["year"] = yr.index.year
    yr["hi"] = yr.mkt >= hi_th
    yr["lo"] = yr.mkt <= lo_th
    tab = yr.groupby("year").agg(avg_vol=("mkt", "mean"), peak_vol=("mkt", "max"), pct_high=("hi", "mean"), pct_calm=("lo", "mean"), days=("mkt", "size"))
    full = mkt.mean()
    tab["verdict"] = np.where(tab.avg_vol > full * 1.05, "More volatile than average",
                              np.where(tab.avg_vol < full * .95, "Calmer than average", "Near average"))
    t = tab.reset_index()
    t.to_csv(RES_DIR / "volatility_regimes_by_year.csv", index=False)
    log("\nVolatility regimes by year (high = top 25% of days, calm = bottom 25%):\n" + t.round(2).to_string(index=False))
    t2 = t.copy()
    t2["avg_vol"] = t2.avg_vol.map("%.2f".format)
    t2["peak_vol"] = t2.peak_vol.map("%.2f".format)
    t2["pct_high"] = (t.pct_high * 100).map("{:.0f}%".format)
    t2["pct_calm"] = (t.pct_calm * 100).map("{:.0f}%".format)
    t2.columns = ["Year", "Avg market volatility", "Peak volatility", "% days volatile", "% days calm", "Trading days", "Verdict"]
    table_fig(t2, "Which years were volatile and which were calm", "table_volatility_regimes.png", "eda")

    sv_ = ref.groupby("sector").rv_20.mean().sort_values()
    nm = ref.date.dt.to_period("M").nunique()
    ne = int((ref.groupby(ref.date.dt.to_period("M")).economic_stress_index.first() > ELEV).sum())
    lines = ["", "-" * 78, "EDA SUMMARY OF FINDINGS", "-" * 78,
             "  Data       : %d rows, %d stocks, %d sectors, %s to %s" % (len(ref), ref.symbol.nunique(), ref.sector.nunique(), ref.date.min().date(), ref.date.max().date()),
             "  Returns    : mean %.3f%%/day, std %.2f%%, skew %.2f, excess kurtosis %.2f -> fat tails, extreme moves are common" % (rr.mean(), rr.std(), rr.skew(), rr.kurt()),
             "  Clustering : |return| autocorrelation lag 1 = %.2f, lag 10 = %.2f -> calm and turbulent spells persist" % (acf[0], acf[9]),
             "  Persistence: Spearman(past 20d vol, next 4w vol) = %.2f -> past volatility carries real information" % rho,
             "  Market vol : peak %.2f (%s), low %.2f (%s)" % (mkt.max(), mkt.idxmax().date(), mkt.min(), mkt.idxmin().date()),
             "  Sectors    : most volatile %s (%.2f), calmest %s (%.2f)" % (sv_.index[-1], sv_.iloc[-1], sv_.index[0], sv_.iloc[0]),
             "  Macro risk : %d of %d months have stress index above %d (elevated-risk months)" % (ne, nm, ELEV)]
    log("\n".join(lines))
    (RES_DIR / "eda_summary.txt").write_text("\n".join(lines))


# =============================================================================================
# 2.  PART 1 - VOLATILITY CLASSIFICATION  (logic unchanged)
# =============================================================================================
def part1_features(d):
    g = d.groupby("symbol")
    d["ewma_vol"] = g.ret.transform(lambda x: np.sqrt((x ** 2).ewm(alpha=.06).mean()))
    d["ewma_vol_fast"] = g.ret.transform(lambda x: np.sqrt((x ** 2).ewm(alpha=.2).mean()))
    gk = 0.5 * np.log(d.high / d.low) ** 2 - (2 * np.log(2) - 1) * np.log(d.close / d.open) ** 2
    d["gk_vol"] = gk.groupby(d.symbol).transform(lambda x: np.sqrt(x.clip(lower=0).rolling(20).mean())) * 100
    d["exp_vol"] = g.ret.transform(lambda x: x.expanding(60).std())
    d["vol_vs_longrun"] = d.rv_20 / d.exp_vol
    d["absret_ma5"] = g.ret.transform(lambda x: x.abs().rolling(5).mean())
    d["max_abs_10"] = g.ret.transform(lambda x: x.abs().rolling(10).max())
    d["mkt_rv20"] = d.groupby("date").rv_20.transform("mean")
    d["sec_rv20"] = d.groupby(["date", "sector"]).rv_20.transform("mean")
    d["rv_vs_mkt"] = d.rv_20 / d.mkt_rv20
    d["rv_vs_sec"] = d.rv_20 / d.sec_rv20
    d["mkt_ret5"] = d.groupby("date").mom_5.transform("mean")
    d["rv_trend"] = d.rv_5 - d.rv_20
    for w in [60, 120]:
        d["rv_" + str(w)] = g.ret.transform(lambda x, w=w: x.rolling(w).std())
    d["vol_of_vol"] = g.rv_5.transform(lambda x: x.rolling(20).std())
    for c in ["rv_20", "ewma_vol", "exp_vol", "rv_60", "gk_vol"]:
        d["xsrank_" + c] = d.groupby("date")[c].rank(pct=True)
    d["rv_ratio_20_120"] = d.rv_20 / d.rv_120
    base = [c for c in d.columns if c.startswith(("ret_lag", "rv_", "mom_", "range_", "vol_z", "ma7_", "ma30_",
                                                  "ma90_", "dd_", "neg_", "sec_"))]
    base = [c for c in base if c not in ("sec_rv20",)]
    extra = ["ewma_vol", "ewma_vol_fast", "gk_vol", "exp_vol", "vol_vs_longrun", "absret_ma5", "max_abs_10",
             "mkt_rv20", "sec_rv20", "rv_vs_mkt", "rv_vs_sec", "mkt_ret5", "rv_trend", "vol_of_vol",
             "rv_ratio_20_120"] + [c for c in d.columns if c.startswith("xsrank_")]
    macro = ["inflation_rate", "interest_rate", "exchange_rate_usd", "oil_price_brent_usd", "real_interest_rate",
             "economic_stress_index"]
    macro = [c for c in d.columns if c in macro or c.endswith("_chg20")]
    feat = list(dict.fromkeys(base + extra + macro + ["absret"]))
    d = d.replace([np.inf, -np.inf], np.nan)
    return d, feat


def part1_label(df, k, scheme):
    fv = df["fwd_vol_" + k]
    q = int(scheme[4:]) / 100                     # top vs bottom q of volatility across stocks on each date
    r = fv.groupby(df.date).rank(pct=True)
    y = pd.Series(np.nan, index=df.index)
    y[r >= 1 - q] = 1
    y[r <= q] = 0
    return y


def part1_metrics(y, p, t):
    pr = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(y, pr), precision=precision_score(y, pr, zero_division=0),
                recall=recall_score(y, pr), f1=f1_score(y, pr), roc_auc=roc_auc_score(y, p))


def run_part1(d, schemes=SCHEMES):
    log("\n" + "=" * 78 + "\nPART 1 - VOLATILITY CLASSIFICATION (a few minutes)\n" + "=" * 78)
    d, feat = part1_features(d.copy())
    for scheme in schemes:
        t0 = time.time()
        rows, preds, imps, bal = [], [], [], []
        for k, h in HORIZONS.items():
            dd = d.dropna(subset=feat + ["fwd_vol_" + k]).copy()
            gap = pd.Timedelta(days=int(h * 1.5) + 1)
            trm = dd.date < CUT - gap
            dd["y"] = part1_label(dd, k, scheme)
            dd = dd.dropna(subset=["y"])
            trm = dd.date < CUT - gap
            tr = dd[trm]
            te = dd[dd.date >= CUT]
            fit = tr[tr.date < VAL_CUT - gap]
            val = tr[tr.date >= VAL_CUT]
            bal.append(dict(horizon=k, n_train=len(tr), pos_train=tr.y.mean(), n_test=len(te), pos_test=te.y.mean()))
            meta = dict(date=te.date.values, symbol=te.symbol.values, sector=te.sector.values)
            for nm in ["Logistic Regression", "Random Forest"]:
                if nm.startswith("Log"):
                    grid = [dict(C=c) for c in (0.05, 0.5, 5)]
                else:
                    grid = [dict(msl=m, md=dp) for m in (20, 60) for dp in (8, None)]
                best = None
                for P in grid:
                    if nm.startswith("Log"):
                        def mk(P=P):
                            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=P["C"]))
                    else:
                        def mk(P=P):
                            return RandomForestClassifier(120, min_samples_leaf=P["msl"], max_depth=P["md"],
                                                          max_features="sqrt", n_jobs=-1, random_state=42)
                    m = mk().fit(fit[feat], fit.y)
                    a = roc_auc_score(val.y, m.predict_proba(val[feat])[:, 1])
                    if best is None or a > best[0]:
                        best = (a, mk)
                m = best[1]().fit(fit[feat], fit.y)
                pv = m.predict_proba(val[feat])[:, 1]
                ts = np.linspace(.2, .7, 51)
                t = ts[np.argmax([f1_score(val.y, (pv >= x).astype(int)) for x in ts])]
                m = best[1]().fit(tr[feat], tr.y)
                p = m.predict_proba(te[feat])[:, 1]
                rows.append(dict(label=scheme, horizon=k, model=nm, threshold=round(float(t), 2), n_test=len(te),
                                 **part1_metrics(te.y, p, t)))
                preds.append(pd.DataFrame(dict(horizon=k, model=nm, y_true=te.y.values.astype(int), proba=p,
                                               threshold=float(t), **meta)))
                if nm == "Random Forest":
                    imp = pd.Series(m.feature_importances_, index=feat).sort_values(ascending=False).head(15)
                    imps.append(pd.DataFrame(dict(horizon=k, feature=imp.index, importance=imp.values)))
                log("  " + scheme + " " + k + " " + nm + " done")
            # reference baseline: rank of trailing volatility (no learning)
            bp = te["xsrank_rv_20"].values
            rows.append(dict(label=scheme, horizon=k, model="Baseline: trailing-volatility rank", threshold=0.5,
                             n_test=len(te), **part1_metrics(te.y, bp, 0.5)))
            preds.append(pd.DataFrame(dict(horizon=k, model="Baseline: trailing-volatility rank",
                                           y_true=te.y.values.astype(int), proba=bp, threshold=0.5, **meta)))
        res = pd.DataFrame(rows).round(3)
        res.to_csv(RES_DIR / ("part1_results_" + scheme + ".csv"), index=False)
        pd.concat(preds).to_csv(RES_DIR / ("part1_predictions_" + scheme + ".csv"), index=False)
        pd.concat(imps).to_csv(RES_DIR / ("part1_rf_importance_" + scheme + ".csv"), index=False)
        pd.DataFrame(bal).round(3).to_csv(RES_DIR / ("part1_label_balance_" + scheme + ".csv"), index=False)
        log("\n--- Part 1 results, label scheme " + scheme + " (top vs bottom " + scheme[4:] + "%) ---")
        log(res.to_string(index=False))
        log("  (" + scheme + " finished in " + str(round(time.time() - t0)) + " s)")


def part1_walkforward(d):
    """Expanding half-year walk-forward CLASSIFICATION (4 weeks ahead) with the SAME label as Part 1:
    top 25% (high) vs bottom 25% (low) volatility stocks on each date."""
    log("\n" + "=" * 78 + "\nPART 1 - walk-forward classification over the full timeline (4 weeks ahead)\n" + "=" * 78)
    d, feat = part1_features(d.copy())
    dd = d.dropna(subset=feat + ["fwd_vol_4w"]).copy()
    dd["y"] = part1_label(dd, "4w", "xs_q25")
    dd = dd.dropna(subset=["y"])
    dd["y"] = dd.y.astype(int)
    blocks = list(pd.date_range("2022-01-01", dd.date.max() + pd.Timedelta(days=1), freq="6MS"))
    out = []
    for b0, b1 in zip(blocks[:-1], blocks[1:]):
        tr = dd[dd.date < b0 - pd.Timedelta(days=31)]
        te = dd[(dd.date >= b0) & (dd.date < b1)]
        if len(te) == 0:
            continue
        m = RandomForestClassifier(80, max_depth=8, min_samples_leaf=100, max_features="sqrt", n_jobs=-1, random_state=42)
        m.fit(tr[feat], tr.y)
        o = te[["date", "symbol", "y"]].copy()
        o["proba"] = m.predict_proba(te[feat])[:, 1]
        out.append(o)
        log("  block %s to %s done (train rows %d)" % (b0.date(), b1.date(), len(tr)))
    o = pd.concat(out)
    o["pred"] = (o.proba >= .5).astype(int)
    o.to_csv(RES_DIR / "part1_walkforward_predictions.csv", index=False)
    om = o.date.dt.to_period("M")
    mp = pd.DataFrame({"proba_actual_high": o[o.y == 1].groupby(om[o.y == 1]).proba.mean(),
                       "proba_actual_low": o[o.y == 0].groupby(om[o.y == 0]).proba.mean(),
                       "accuracy": (o.pred == o.y).groupby(om).mean()})
    mv = dd.groupby(dd.date.dt.to_period("M")).fwd_vol_4w.mean().rename("actual_vol")
    pd.concat([mp, mv], axis=1).to_csv(RES_DIR / "part1_walkforward_monthly.csv")
    r = pd.DataFrame([dict(rows=len(o), accuracy=accuracy_score(o.y, o.pred), precision=precision_score(o.y, o.pred),
                           recall=recall_score(o.y, o.pred), f1=f1_score(o.y, o.pred), roc_auc=roc_auc_score(o.y, o.proba))]).round(3)
    r.to_csv(RES_DIR / "part1_walkforward_summary.csv", index=False)
    log(r.to_string(index=False))


# =============================================================================================
# 3.  PART 2 - MACROECONOMIC RISK
# =============================================================================================
def build_monthly(d):
    """One row per month: macro indicators + market-level conditions built from the refined stock data."""
    d = d.copy()
    d["ym"] = d.date.dt.to_period("M")
    mac_cols = [c for c in MACRO if c in d.columns]
    M = d.groupby("ym")[mac_cols].first()
    daily = d.groupby("date").agg(mkt_ret=("ret", "mean"), mkt_rv20=("rv_20", "mean"), mkt_rv5=("rv_5", "mean"),
                                  mkt_range=("range_ma10", "mean"), mkt_dd=("dd_252", "mean"),
                                  mkt_mom20=("mom_20", "mean"))
    daily["breadth"] = d.groupby("date").ret.apply(lambda x: (x > 0).mean())
    daily["disp"] = d.groupby("date").ret.std()                                   # cross-sectional dispersion
    daily["frac_dd10"] = d.groupby("date").dd_252.apply(lambda x: (x < -10).mean())  # share of stocks >10% below 1y high
    daily["frac_hivol"] = d.groupby("date").rv_20.apply(lambda x: (x > 2.5).mean())  # share of stocks with high volatility
    daily["ym"] = daily.index.to_period("M")
    mk = daily.groupby("ym").agg(mkt_vol=("mkt_rv20", "last"), mkt_vol_5d=("mkt_rv5", "last"),
                                 mkt_ret=("mkt_ret", "mean"), mkt_range=("mkt_range", "last"),
                                 mkt_dd=("mkt_dd", "last"), mkt_mom20=("mkt_mom20", "last"),
                                 breadth=("breadth", "mean"), disp=("disp", "mean"),
                                 frac_dd10=("frac_dd10", "last"), frac_hivol=("frac_hivol", "last"))
    # LEAKAGE FIX: economic_stress_index is an exact linear function (R2 = 1.0) of the raw macro LEVELS, so feeding
    # those levels as features lets a model read the label off directly. Only changes / momentum / market-based
    # features are used, so the models must genuinely forecast.
    Z = pd.DataFrame(index=M.index)
    Z["infl_chg_1m"] = M.inflation_rate.diff(1)
    Z["infl_chg_3m"] = M.inflation_rate.diff(3)
    Z["infl_chg_6m"] = M.inflation_rate.diff(6)
    Z["rate_chg_1m"] = M.interest_rate.diff(1)
    Z["rate_chg_3m"] = M.interest_rate.diff(3)
    Z["rate_chg_6m"] = M.interest_rate.diff(6)
    Z["real_rate_chg_3m"] = M.real_interest_rate.diff(3)
    Z["fx_chg_1m"] = M.exchange_rate_usd.pct_change() * 100
    Z["fx_chg_3m"] = M.exchange_rate_usd.pct_change(3) * 100
    Z["fx_chg_6m"] = M.exchange_rate_usd.pct_change(6) * 100
    Z["fx_vol_6m"] = Z.fx_chg_1m.rolling(6, min_periods=3).std()
    Z["oil_chg_3m"] = M.oil_price_brent_usd.pct_change(3) * 100
    Z["oil_vol_6m"] = M.oil_price_brent_usd.pct_change().rolling(6, min_periods=3).std() * 100
    if "foreign_reserves_usd_billion" in M:
        Z["res_chg_3m"] = M.foreign_reserves_usd_billion.diff(3)
        Z["res_chg_6m"] = M.foreign_reserves_usd_billion.diff(6)
    if "gold_price_pkr_10g" in M:
        Z["gold_chg_3m"] = M.gold_price_pkr_10g.pct_change(3) * 100
    Z["psx_mkt_vol"] = mk.mkt_vol
    Z["psx_mkt_vol_5d"] = mk.mkt_vol_5d
    Z["psx_mkt_ret"] = mk.mkt_ret
    Z["psx_ret_3m"] = mk.mkt_ret.rolling(3, min_periods=1).mean()
    Z["psx_vol_chg_1m"] = Z.psx_mkt_vol.diff(1)
    Z["psx_vol_chg_3m"] = Z.psx_mkt_vol.diff(3)
    Z["psx_vol_ratio_3_12"] = Z.psx_mkt_vol.rolling(3, min_periods=1).mean() / Z.psx_mkt_vol.rolling(12, min_periods=3).mean()
    Z["psx_range"] = mk.mkt_range
    Z["psx_drawdown"] = mk.mkt_dd
    Z["psx_dd_chg_3m"] = Z.psx_drawdown.diff(3)
    Z["psx_breadth"] = mk.breadth
    Z["psx_breadth_3m"] = mk.breadth.rolling(3, min_periods=1).mean()
    Z["psx_mom20"] = mk.mkt_mom20
    # ---- additional engineered features
    Z["psx_disp"] = mk.disp
    Z["psx_disp_chg_3m"] = Z.psx_disp.diff(3)
    Z["psx_frac_dd10"] = mk.frac_dd10
    Z["psx_frac_hivol"] = mk.frac_hivol
    Z["psx_frac_hivol_chg_3m"] = Z.psx_frac_hivol.diff(3)
    Z["infl_chg_3m_lag3"] = Z.infl_chg_3m.shift(3)                                 # lagged macro momentum
    Z["rate_chg_3m_lag3"] = Z.rate_chg_3m.shift(3)
    Z["fx_chg_3m_lag3"] = Z.fx_chg_3m.shift(3)
    Z["infl_accel"] = Z.infl_chg_3m - Z.infl_chg_3m.shift(3)                       # acceleration of inflation
    Z["fx_accel"] = Z.fx_chg_3m - Z.fx_chg_3m.shift(3)
    Z["real_rate_trend_6m"] = M.real_interest_rate.diff(6)
    Z["macro_pressure"] = (Z.infl_chg_3m.rank(pct=True) + Z.fx_chg_3m.rank(pct=True) + Z.rate_chg_3m.rank(pct=True)) / 3
    Z["mkt_stress_combo"] = Z.psx_mkt_vol * (1 - Z.psx_breadth)                    # volatility x weak breadth
    return M, Z


def p2_metrics(y, p, s):
    return dict(accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
                precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p, zero_division=0),
                f1=f1_score(y, p, zero_division=0), mcc=matthews_corrcoef(y, p),
                roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s))


def p2_models():
    # elevated months are rare in the training history, so the classifiers are trained class-balanced
    # (standard practice for imbalanced forecasting); thresholds are then chosen causally in run_part2
    imp = SimpleImputer(strategy="median")
    return {
        "Logistic Regression": make_pipeline(imp, StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipeline(imp, RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=2,
                                                                   class_weight="balanced_subsample", random_state=42)),
        "Gradient Boosting": make_pipeline(imp, GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                                                           learning_rate=0.08, subsample=0.8,
                                                                           random_state=42)),
    }


def run_part2(d):
    log("\n" + "=" * 78 + "\nPART 2 - MACROECONOMIC RISK (elevated stress periods)\n" + "=" * 78)
    M, Z = build_monthly(d)
    elev = (M.economic_stress_index > ELEV).astype(int)
    pd.concat([M, Z.add_prefix("z_")], axis=1).to_csv(RES_DIR / "part2_monthly_data.csv")
    start = pd.Period(P2_START, freq="M")
    first_el = elev[elev == 1].index[0]
    last_el = elev[elev == 1].index[-1]
    onset_end = first_el + 5                                   # first 6 elevated months = "onset"

    def phase(t):
        if t < first_el:
            return "Pre-episode"
        if t <= onset_end:
            return "Onset (first 6 elevated months)"
        if t <= last_el:
            return "Plateau (rest of episode)"
        return "Post-episode"

    log("  monthly observations: %d | features: %d | elevated months (stress > %d): %d (%s to %s)" % (
        len(Z), Z.shape[1], ELEV, elev.sum(), first_el, last_el))
    res, preds, imp_rows, coef_rows = [], [], [], []
    for h in P2_H:
        target = elev.shift(-h)
        idx = [i for i in Z.index if not np.isnan(target[i])]
        out = {n: [] for n in list(p2_models()) + ["Baseline"]}
        thr = {n: [] for n in out}
        hist = {n: [] for n in out}                              # (month, proba, y) of forecasts already made
        ys, months, cur, fallback = [], [], [], 0
        for i in idx:
            if i < start:
                continue
            trj = [j for j in idx if j + h <= i]               # only labels already observed at month i
            if len(trj) < MIN_TRAIN_MONTHS:
                continue
            ys.append(target[i])
            months.append(i)
            cur.append(elev[i])
            out["Baseline"].append(float(elev[i]))
            thr["Baseline"].append(.5)
            for n, mdl in p2_models().items():
                if target[trj].nunique() < 2:                   # no elevated month seen yet -> predict the only class
                    pv = float(target[trj].iloc[0])
                    fallback += 1
                else:
                    mdl.fit(Z.loc[trj], target[trj])
                    pv = mdl.predict_proba(Z.loc[[i]])[:, 1][0]
                # decision threshold: best-F1 cut-off on PAST forecasts whose outcome is already known (no look-ahead)
                kn = [(p_, y_) for (j_, p_, y_) in hist[n] if j_ + h <= i]
                t_ = .5
                if len(kn) >= 6 and sum(y_ for _, y_ in kn) >= 2 and sum(1 - y_ for _, y_ in kn) >= 2:
                    kp, ky = np.array([a for a, _ in kn]), np.array([b for _, b in kn])
                    grid = np.arange(.15, .86, .05)
                    f = [f1_score(ky, (kp >= g).astype(int), zero_division=0) for g in grid]
                    best = [g for g, v in zip(grid, f) if v >= max(f) - 1e-9]
                    t_ = float(min(best, key=lambda g: abs(g - .5)))
                out[n].append(pv)
                thr[n].append(t_)
                hist[n].append((i, pv, int(target[i])))
        ys = np.array(ys)
        for n, s in out.items():
            s = np.array(s)
            p = (s >= np.array(thr[n])).astype(int)
            name = "Baseline: persistence (stress>" + str(ELEV) + " now)" if n == "Baseline" else n
            res.append(dict(horizon=str(h) + " month ahead", model=name, n_months=len(ys), **p2_metrics(ys, p, s),
                            confusion_TN_FP_FN_TP=str(confusion_matrix(ys, p, labels=[0, 1]).ravel().tolist())))
            tgt_m = [m_ + h for m_ in months]
            preds.append(pd.DataFrame(dict(horizon=str(h) + " month ahead", model=name, month=[str(m_) for m_ in months],
                                           target_month=[str(t) for t in tgt_m], y_true=ys.astype(int), proba=s,
                                           threshold=thr[n], state_now=cur, phase=[phase(t) for t in tgt_m])))
        full = list(idx)
        rf = p2_models()["Random Forest"].fit(Z.loc[full], target[full])
        fi = pd.Series(rf[-1].feature_importances_, index=Z.columns).sort_values(ascending=False)
        imp_rows.append(pd.DataFrame(dict(horizon=str(h) + " month ahead", feature=fi.index, importance=fi.values)))
        lr = p2_models()["Logistic Regression"].fit(Z.loc[full], target[full])
        coef = pd.Series(lr[-1].coef_[0], index=Z.columns)
        coef_rows.append(pd.DataFrame(dict(horizon=str(h) + " month ahead", feature=coef.index, coef=coef.values)))
    r = pd.DataFrame(res)
    r.round(3).to_csv(RES_DIR / "part2_macro_risk_results.csv", index=False)
    pr = pd.concat(preds)
    pr.to_csv(RES_DIR / "part2_predictions.csv", index=False)
    pd.concat(imp_rows).to_csv(RES_DIR / "part2_rf_importance.csv", index=False)
    pd.concat(coef_rows).to_csv(RES_DIR / "part2_lr_coefficients.csv", index=False)
    # accuracy / recall by phase of the stress episode
    ph = []
    for (h, m_, p_), s in pr.groupby(["horizon", "model", "phase"]):
        pred = (s.proba >= s.threshold).astype(int)
        ph.append(dict(horizon=h, model=m_, phase=p_, n=len(s), accuracy=accuracy_score(s.y_true, pred),
                       recall=recall_score(s.y_true, pred, zero_division=0) if s.y_true.sum() else np.nan))
    pd.DataFrame(ph).round(3).to_csv(RES_DIR / "part2_phase_results.csv", index=False)
    log("\n--- Part 2 results (walk-forward, test months from " + P2_START + ") ---")
    log(r.round(3).drop(columns=["balanced_accuracy", "mcc", "pr_auc"]).to_string(index=False))
    log("\n--- Part 2 accuracy by phase of the stress episode ---")
    log(pd.DataFrame(ph).round(2).pivot_table(index=["horizon", "model"], columns="phase", values="accuracy").to_string())


# =============================================================================================
# GRAPHS - kept to the essentials (4 for Part 1, 4 for Part 2)
# =============================================================================================
def plots_part1():
    hz = list(HORIZONS)
    models = ["Logistic Regression", "Random Forest"]
    cols = [C_LR, C_RF]
    BASE = "Baseline: trailing-volatility rank"
    scheme = "xs_q25"
    files = [RES_DIR / ("part1_" + n + "_" + scheme + ".csv") for n in ("results", "predictions", "rf_importance")]
    if not all(f.exists() for f in files):
        log("  (no Part 1 results found - run with --part1 first)")
        return
    res, pr, fi = (pd.read_csv(f) for f in files)
    tag = "high vs low volatility stocks (top/bottom 25%)"

    # P1-1 performance by horizon
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, met in zip(axes, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        ser = {m.split(":")[0]: [res[(res.model == m) & (res.horizon == h)][met].values[0] for h in hz] for m in models + [BASE]}
        grouped_bars(ax, hz, ser, cols + [C_BASE], met.replace("roc_auc", "ROC-AUC"), ylim=(.4, 1.08))
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Part 1 - predicting stock volatility 1, 2, 4 and 8 weeks ahead (" + tag + ")", y=1.03)
    save_fig(fig, "part1", "p1_1_performance_by_horizon.png")

    # P1-2 ROC-AUC curves (top) and precision-recall curves (bottom)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, h in zip(axes[0], hz):
        for m, c in zip(models + [BASE], cols + [C_BASE]):
            s = pr[(pr.horizon == h) & (pr.model == m)]
            fpr, tpr, _ = roc_curve(s.y_true, s.proba)
            a_ = roc_auc_score(s.y_true, s.proba)
            ax.plot(fpr, tpr, color=c, ls="--" if m == BASE else "-", lw=2, label=m.split(":")[0] + " (AUC = %.3f)" % a_)
            if m == "Random Forest":
                ax.fill_between(fpr, 0, tpr, color=c, alpha=.12)
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1, label="random guess (AUC = 0.5)")
        ax.set_title("ROC-AUC curve - " + h + " ahead")
        ax.set_xlabel("False positive rate")
        ax.legend(fontsize=7, loc="lower right")
    axes[0, 0].set_ylabel("True positive rate")
    for ax, h in zip(axes[1], hz):
        for m, c in zip(models + [BASE], cols + [C_BASE]):
            s = pr[(pr.horizon == h) & (pr.model == m)]
            pp, rr, _ = precision_recall_curve(s.y_true, s.proba)
            ax.plot(rr, pp, color=c, ls="--" if m == BASE else "-", lw=2, label=m.split(":")[0] + " (AP = %.3f)" % average_precision_score(s.y_true, s.proba))
        ax.set_title("Precision-recall curve - " + h + " ahead")
        ax.set_xlabel("Recall")
        ax.set_ylim(.4, 1.02)
        ax.legend(fontsize=7, loc="lower left")
    axes[1, 0].set_ylabel("Precision")
    save_fig(fig, "part1", "p1_2_roc_auc_and_precision_recall_curves.png")

    # P1-3 confusion matrices (Random Forest, all horizons)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, h in zip(axes, hz):
        s = pr[(pr.horizon == h) & (pr.model == "Random Forest")]
        y_, p_ = s.y_true, (s.proba >= s.threshold).astype(int)
        cm = confusion_matrix(y_, p_, labels=[0, 1])
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, "%d\n(%.0f%%)" % (cm[i, j], 100 * cmn[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if cmn[i, j] > .55 else "black")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted low", "Predicted high"])
        ax.set_yticklabels(["Actual low", "Actual high"])
        ax.set_title("%s ahead: accuracy %.2f, recall %.2f" % (h, accuracy_score(y_, p_), recall_score(y_, p_)))
        ax.grid(False)
    fig.suptitle("Part 1 - Random Forest: how many high- and low-volatility stocks were classified correctly (test period)", y=1.04)
    save_fig(fig, "part1", "p1_3_confusion_matrices.png")

    # P1-4 actual vs predicted high-volatility state over the FULL timeline
    wf = RES_DIR / "part1_walkforward_monthly.csv"
    if wf.exists():
        w = pd.read_csv(wf, index_col=0)
        w.index = pd.PeriodIndex(w.index, freq="M")
        w = w.sort_index()
        x = w.index.to_timestamp()
        sm = pd.read_csv(RES_DIR / "part1_walkforward_summary.csv").iloc[0]
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
        ax = axes[0]
        ax.plot(x, w.proba_actual_high, color=C_RISK, lw=2.2, marker="o", ms=3, label="Stocks that ACTUALLY became high-volatility")
        ax.plot(x, w.proba_actual_low, color=C_LR, lw=2.2, marker="o", ms=3, label="Stocks that ACTUALLY stayed low-volatility")
        ax.fill_between(x, w.proba_actual_low, w.proba_actual_high, color="grey", alpha=.15)
        first = w.proba_actual_high.dropna().index[0].to_timestamp()
        ax.axvspan(x.min(), first, color="grey", alpha=.12, label="initial training period (no forecasts yet)")
        ax.axhline(.5, color="k", ls="--", lw=.8, label="decision line (0.5)")
        ax.set_ylabel("model's predicted P(high volatility)")
        ax.set_title("Part 1 - actual vs predicted: the model gives high-volatility stocks higher scores, month after month "
                     "(walk-forward, 4 weeks ahead: accuracy %.2f, precision %.2f, recall %.2f, AUC %.2f)" % (sm.accuracy, sm.precision, sm.recall, sm.roc_auc), fontsize=9)
        ax.legend(fontsize=8, loc="upper left")
        ax2 = axes[1]
        ax2.plot(x, w.accuracy * 100, color=C_LR, lw=2.2, marker="o", ms=3, label="Model accuracy: % of stocks where predicted = actual")
        hi_ = w.actual_vol.quantile(.75)
        lo_ = w.actual_vol.quantile(.25)
        ax2.fill_between(x, 40, 100, where=(w.actual_vol >= hi_).values, color=C_RISK, alpha=.22, label="actually volatile months (top 25%)")
        ax2.fill_between(x, 40, 100, where=(w.actual_vol <= lo_).values, color=C_RF, alpha=.22, label="actually calm months (bottom 25%)")
        ax2.axhline(50, color="k", ls=":", lw=.8)
        ax2.set_ylim(40, 100)
        ax2.set_ylabel("prediction accuracy (%)")
        ax2.set_title("Predicted vs actual agreement in each month, with the volatile (red) and calm (green) periods behind it")
        ax2.set_xlim(x.min(), x.max())
        ax2.legend(fontsize=8, loc="lower left")
        save_fig(fig, "part1", "p1_4_actual_vs_predicted_volatility.png")
    else:
        log("  (run --wf1 once to build the full-timeline actual-vs-predicted graph)")

    # P1-5 results table (all metrics)
    t = res[["horizon", "model", "accuracy", "precision", "recall", "f1", "roc_auc"]].copy()
    t["model"] = t.model.str.replace("Baseline: trailing-volatility rank", "Baseline (trailing vol)")
    t["_o"] = t.horizon.map({h: i for i, h in enumerate(hz)})
    t = t.sort_values(["_o", "model"]).drop(columns="_o")
    t.to_csv(RES_DIR / "part1_results_table.csv", index=False)
    for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        t[c] = t[c].map(lambda v: "%.3f" % v)
    table_fig(t, "Part 1 - results table (all models, all horizons)", "p1_5_results_table.png", "part1")


def plots_part2():
    files = [RES_DIR / n for n in ("part2_macro_risk_results.csv", "part2_predictions.csv", "part2_monthly_data.csv",
                                   "part2_rf_importance.csv", "part2_lr_coefficients.csv")]
    if not all(f.exists() for f in files):
        log("  (no Part 2 results found - run with --part2 first)")
        return
    res, pr, mo, fi, co = (pd.read_csv(f, index_col=0) if "monthly" in f.name else pd.read_csv(f) for f in files)
    mo.index = pd.PeriodIndex(mo.index, freq="M")
    hz = [str(h) + " month ahead" for h in P2_H]
    models = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    base = [m for m in res.model.unique() if m.startswith("Baseline")][0]
    allm = models + [base]
    cols = [C_LR, C_RF, C_GB, C_BASE]

    # P2-1 forecasts vs what happened
    fig, axes = plt.subplots(len(hz), 1, figsize=(11.5, 3.1 * len(hz)))
    for ax, h in zip(axes, hz):
        s0 = pr[(pr.horizon == h) & (pr.model == models[0])]
        xm = pd.PeriodIndex(s0.target_month, freq="M").to_timestamp()
        ax.fill_between(xm, 0, s0.y_true.values, step="mid", color=C_RISK, alpha=.15, label="Actual elevated-risk months")
        for m, c in zip(models, cols):
            s = pr[(pr.horizon == h) & (pr.model == m)]
            ax.plot(xm, s.proba.values, color=c, lw=1.6, label=m)
        ax.axhline(.5, color="k", ls="--", lw=.7)
        ax.axvspan(mo.index.to_timestamp().min(), xm.min(), color="grey", alpha=.12, label="initial training period" if h == hz[0] else None)
        ax.set_xlim(mo.index.to_timestamp().min(), mo.index.to_timestamp().max() + pd.Timedelta(days=30))
        ax.set_ylim(-.03, 1.05)
        ax.set_ylabel("P(elevated risk)")
        ax.set_title("Forecast " + h.replace(" ahead", "s ahead") + ": predicted probability vs what happened")
        if h == hz[0]:
            ax.legend(fontsize=7, ncol=4, loc="lower left")
    save_fig(fig, "part2", "p2_1_forecasts_vs_actual_risk.png")

    # P2-2 line graph of metrics by horizon
    xh = [int(h.split()[0]) for h in hz]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (met, nm) in zip(axes, [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("roc_auc", "ROC-AUC")]):
        for m, c in zip(allm, cols):
            ax.plot(xh, [res[(res.model == m) & (res.horizon == h)][met].values[0] for h in hz], marker="o", color=c,
                    ls="--" if m == base else "-", label=m.split(":")[0])
        ax.set_xticks(xh)
        ax.set_xlabel("forecast horizon (months ahead)")
        ax.set_ylim(.3, 1.02)
        ax.set_title(nm)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Part 2 - forecast quality as the horizon grows", y=1.03)
    save_fig(fig, "part2", "p2_2_metrics_by_horizon_lines.png")

    # P2-3 macro and market drivers
    h3 = "3 month ahead"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    s = fi[fi.horizon == h3].head(10).iloc[::-1]
    axes[0].barh(s.feature, s.importance, color=C_RF)
    axes[0].set_title("What drives macro risk 3 months ahead (Random Forest)")
    c_ = co[co.horizon == h3].copy()
    c_["a"] = c_.coef.abs()
    c_ = c_.sort_values("a", ascending=False).head(10).iloc[::-1]
    axes[1].barh(c_.feature, c_.coef, color=[C_RISK if v > 0 else C_LR for v in c_.coef])
    axes[1].axvline(0, color="k", lw=.8)
    axes[1].set_title("Logistic Regression coefficients (red = raises risk)")
    save_fig(fig, "part2", "p2_3_risk_drivers.png")

    # P2-4 results table (precision / recall with 95% Wilson confidence intervals: small test sample)
    def wilson(k, n, z=1.96):
        if n == 0:
            return (np.nan, np.nan)
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - w, min(1.0, c + w)

    t = res[["horizon", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "confusion_TN_FP_FN_TP"]].copy()
    pc, rc = [], []
    for cm_s in t.confusion_TN_FP_FN_TP:
        tn, fp, fn, tp = eval(cm_s)
        a, b = wilson(tp, tp + fp)
        c, d = wilson(tp, tp + fn)
        pc.append("[%.2f-%.2f]" % (a, b))
        rc.append("[%.2f-%.2f]" % (c, d))
    t["precision 95% CI"] = pc
    t["recall 95% CI"] = rc
    t.to_csv(RES_DIR / "part2_results_with_ci.csv", index=False)
    t["model"] = t.model.str.replace("Baseline: persistence (stress>120 now)", "Baseline (persistence)", regex=False)
    t["horizon"] = t.horizon.str.replace(" ahead", "")
    for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        t[c] = t[c].map(lambda v: "%.3f" % v)
    t = t[["horizon", "model", "accuracy", "precision", "precision 95% CI", "recall", "recall 95% CI", "f1", "roc_auc", "confusion_TN_FP_FN_TP"]]
    t = t.rename(columns={"confusion_TN_FP_FN_TP": "[TN, FP, FN, TP]"})
    table_fig(t, "Part 2 - results table (95%% CIs: only %d test months, so single values are uncertain)" % res.n_months.min(), "p2_4_results_table.png", "part2")


def plot_conclusion():
    """One image: best model per horizon for Part 1 and Part 2."""
    f1_ = RES_DIR / "part1_results_xs_q25.csv"
    f2_ = RES_DIR / "part2_macro_risk_results.csv"
    if not (f1_.exists() and f2_.exists()):
        return
    r1, r2 = pd.read_csv(f1_), pd.read_csv(f2_)
    hz1 = list(HORIZONS)
    hz2 = [str(h) + " month ahead" for h in P2_H]
    m1 = ["Logistic Regression", "Random Forest", "Baseline: trailing-volatility rank"]
    m2 = ["Logistic Regression", "Random Forest", "Gradient Boosting", [m for m in r2.model.unique() if m.startswith("Baseline")][0]]
    col = [C_LR, C_RF, C_GB, C_BASE]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for r_i, (met, nm) in enumerate([("roc_auc", "ROC-AUC"), ("f1", "F1-score")]):
        for c_i, (res, hz, models, lab, cols_) in enumerate([(r1, hz1, m1, "Part 1 - volatility (weeks ahead)", [C_LR, C_RF, C_BASE]),
                                                             (r2, hz2, m2, "Part 2 - macro risk (months ahead)", col)]):
            ax = axes[r_i, c_i]
            n = len(models)
            w = .8 / n
            for k, (m, c) in enumerate(zip(models, cols_)):
                v = [res[(res.model == m) & (res.horizon == h)][met].values[0] for h in hz]
                ax.bar(np.arange(len(hz)) + (k - (n - 1) / 2) * w, v, w, color=c, label=m.split(":")[0] if not m.startswith("Baseline") else "Baseline")
            for j, h in enumerate(hz):                                   # star the best ML model (baseline excluded)
                sub = res[(res.horizon == h) & (~res.model.str.startswith("Baseline"))]
                bm = sub.loc[sub[met].idxmax()]
                k = models.index(bm.model)
                ax.text(j + (k - (n - 1) / 2) * w, bm[met] + .02, "★", ha="center", fontsize=14, color="k")
                ax.text(j, .43, bm.model.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF").replace("Gradient Boosting", "GB") + "\n%.3f" % bm[met],
                        ha="center", fontsize=8, weight="bold")
            ax.set_xticks(range(len(hz)))
            ax.set_xticklabels([h.replace(" month ahead", " mo") for h in hz])
            ax.set_ylim(.4, 1.1)
            ax.set_title(lab + " - " + nm)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8, loc="upper left", ncol=3)
            if r_i == 0 and c_i == 1:
                ax.legend(fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Conclusion - best machine-learning model at each horizon (star = best ML model; grey = no-learning baseline)", y=1.0)
    save_fig(fig, "part2", "conclusion_best_model_by_horizon.png")


def run_plots():
    log("\n" + "=" * 78 + "\nGRAPHS (Part 1 and Part 2)\n" + "=" * 78)
    plots_part1()
    plots_part2()
    plot_conclusion()
    if SHOW:
        plt.show()


# =============================================================================================
def main():
    args = set(a for a in sys.argv[1:] if a.startswith("--"))
    do_eda, do1, do2, dop = "--eda" in args, "--part1" in args, "--part2" in args, "--plots" in args
    if not (do_eda or do1 or do2 or dop or "--wf1" in args):
        do_eda = do1 = do2 = dop = True
    d = None
    if do_eda or do1 or do2 or "--wf1" in args:
        d = get_data(skip_preprocess="--skip-preprocess" in args)
    if do_eda:
        run_eda(d)
    if do1:
        run_part1(d)
    if do2:
        run_part2(d)
    if "--wf1" in args or do1:
        part1_walkforward(d)
    if dop or do1 or do2:
        run_plots()
    log("\nDone. Tables are in " + str(RES_DIR) + " and graphs in " + str(OUT_DIR / "graphs"))


if __name__ == "__main__":
    main()
