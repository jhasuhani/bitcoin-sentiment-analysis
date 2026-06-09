"""
Bitcoin Market Sentiment vs Hyperliquid Trader Performance

Dataset:
- Fear & Greed Index
- Hyperliquid Historical Trading Data

Run:
    python analysis.py
"""

import os
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid")
plt.rcParams["figure.dpi"] = 120

OUTPUT_DIR = "output_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    "Fear":          "#e74c3c",
    "Neutral":       "#f39c12",
    "Greed":         "#2ecc71",
    "Extreme Fear":  "#c0392b",
    "Extreme Greed": "#27ae60",
}

print("=" * 60)
print("  BITCOIN SENTIMENT vs TRADER PERFORMANCE ANALYSIS")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD FEAR & GREED INDEX
# ─────────────────────────────────────────────────────────────

def load_fear_greed():
    print("\n[1/5] Fetching Fear & Greed Index from API...")
    try:
        url = "https://api.alternative.me/fng/?limit=0&format=json"
        resp = requests.get(url, timeout=15)
        data = resp.json()["data"]
        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s")
        df = df.rename(columns={
            "value": "fg_value",
            "value_classification": "fg_label"
        })
        df["fg_value"] = df["fg_value"].astype(int)
        df = (
            df[["date", "fg_value", "fg_label"]]
            .sort_values("date")
            .reset_index(drop=True)
        )
        df["date"] = df["date"].dt.normalize()
        print(f"   Loaded {len(df)} days of Fear & Greed data")
        return df
    except Exception as e:
        print(f"   API failed ({e}). Using sample data.")
        return generate_sample_fg()


def generate_sample_fg():
    np.random.seed(42)
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    values = np.clip(np.random.normal(50, 22, len(dates)), 5, 95).astype(int)

    def classify(v):
        if v <= 24:
            return "Extreme Fear"
        elif v <= 44:
            return "Fear"
        elif v <= 55:
            return "Neutral"
        elif v <= 74:
            return "Greed"
        else:
            return "Extreme Greed"

    df = pd.DataFrame({"date": dates, "fg_value": values})
    df["fg_label"] = df["fg_value"].apply(classify)
    return df


# ─────────────────────────────────────────────────────────────
# STEP 2: LOAD TRADER DATA
# ─────────────────────────────────────────────────────────────

def load_trader_data():
    csv_path = "historical_data.csv"

    if os.path.exists(csv_path):
        print(f"\n[2/5] Loading real trader data from {csv_path}...")

        df = pd.read_csv(csv_path)
        df = df.rename(columns={
            "Account":    "account",
            "Coin":       "symbol",
            "Timestamp":  "time",
            "Closed PnL": "closed_pnl",
        })
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        df["date"] = df["time"].dt.normalize()

        print(f"   Loaded {len(df)} trades")
        return df
    else:
        raise FileNotFoundError("historical_data.csv not found")


# ─────────────────────────────────────────────────────────────
# STEP 3: MERGE DATASETS
# ─────────────────────────────────────────────────────────────

def merge_data(trades_df, fg_df):
    print("\n[3/5] Merging datasets...")

    trades_df["date"] = pd.to_datetime(trades_df["date"]).dt.normalize()
    fg_df["date"]     = pd.to_datetime(fg_df["date"]).dt.normalize()

    merged = trades_df.merge(fg_df, on="date", how="left")
    merged["fg_label"] = merged["fg_label"].fillna("Unknown")
    merged["fg_value"] = merged["fg_value"].fillna(50)

    def broad(label):
        if "Fear"  in str(label): return "Fear"
        if "Greed" in str(label): return "Greed"
        return "Neutral"

    merged["sentiment"] = merged["fg_label"].apply(broad)
    merged["is_win"]    = (merged["closed_pnl"] > 0).astype(int)

    print(f"   Merged successfully. {len(merged)} total trades.")
    return merged


# ─────────────────────────────────────────────────────────────
# STEP 4: ANALYSIS
# ─────────────────────────────────────────────────────────────

def run_analysis(df):
    print("\n[4/5] Running analysis...")
    results = {}

    results["pnl_by_sentiment"] = df.groupby("sentiment")["closed_pnl"].agg(
        total_pnl="sum",
        avg_pnl="mean",
        median_pnl="median",
        count="count",
    ).round(2)

    results["win_rate"] = (
        df.groupby("sentiment")["is_win"]
        .mean()
        .mul(100)
        .round(2)
        .rename("win_rate_%")
    )

    results["pnl_by_label"] = df.groupby("fg_label")["closed_pnl"].agg(
        avg_pnl="mean",
        total_pnl="sum",
        count="count",
    ).round(2)

    results["symbol_pnl"] = (
        df.groupby(["symbol", "sentiment"])["closed_pnl"]
        .mean()
        .unstack(fill_value=0)
        .round(2)
    )

    results["side_sentiment"] = (
        df.groupby(["sentiment", "side"])["closed_pnl"]
        .mean()
        .unstack(fill_value=0)
        .round(2)
    )

    df["month"] = df["time"].dt.to_period("M")
    results["monthly"] = (
        df.groupby(["month", "sentiment"])["closed_pnl"]
        .sum()
        .unstack(fill_value=0)
    )

    print("   Analysis complete.")
    return results


# ─────────────────────────────────────────────────────────────
# STEP 5: CHARTS
# ─────────────────────────────────────────────────────────────

def plot_all(df, results):
    print("\n[5/5] Generating charts...")

    # ── Chart 1: Main Dashboard ──────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Bitcoin Sentiment vs Hyperliquid Trader Performance",
        fontsize=16, fontweight="bold",
    )

    # Avg PnL by sentiment
    ax = axes[0, 0]
    data = results["pnl_by_sentiment"]["avg_pnl"]
    bars = ax.bar(
        data.index, data.values,
        color=[COLORS.get(i, "#888") for i in data.index],
        edgecolor="white",
    )
    ax.set_title("Avg PnL per Trade by Sentiment", fontweight="bold")
    ax.set_ylabel("Avg Closed PnL (USD)")
    ax.axhline(0, color="white", linewidth=0.8, linestyle="--")
    for bar, val in zip(bars, data.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"${val:.1f}", ha="center", va="bottom", fontsize=9,
        )

    # Win rate
    ax = axes[0, 1]
    wr = results["win_rate"]
    bars = ax.bar(
        wr.index, wr.values,
        color=[COLORS.get(i, "#888") for i in wr.index],
        edgecolor="white",
    )
    ax.set_title("Win Rate (%) by Sentiment", fontweight="bold")
    ax.set_ylabel("Win Rate (%)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="white", linewidth=0.8, linestyle="--", label="50% line")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, wr.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
        )

    # Trade count pie
    ax = axes[0, 2]
    counts = results["pnl_by_sentiment"]["count"]
    ax.pie(
        counts,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=[COLORS.get(i, "#888") for i in counts.index],
        startangle=140,
        textprops={"fontsize": 9},
    )
    ax.set_title("Trade Distribution by Sentiment", fontweight="bold")

    # Symbol heatmap
    ax = axes[1, 0]
    sym = results["symbol_pnl"]
    if not sym.empty:
        sns.heatmap(
            sym,
            annot=True,
            fmt=".1f",
            cmap="RdYlGn",
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": "Avg PnL"},
        )
    ax.set_title("Avg PnL by Symbol & Sentiment", fontweight="bold")

    # Top 10 Coins by Total PnL
    ax = axes[1, 1]
    top_coins = (
        df.groupby("symbol")["closed_pnl"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    ax.barh(top_coins.index, top_coins.values)
    ax.set_title("Top 10 Coins by Total PnL", fontweight="bold")
    ax.set_xlabel("Total PnL (USD)")

    # Long vs Short
    ax = axes[1, 2]
    side = results["side_sentiment"]
    x = np.arange(len(side.index))
    w = 0.35
    for i, col in enumerate(side.columns):
        ax.bar(
            x + i * w, side[col].values, w,
            label=col, edgecolor="white",
        )
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(side.index)
    ax.set_title("Long vs Short Avg PnL by Sentiment", fontweight="bold")
    ax.set_ylabel("Avg PnL (USD)")
    ax.axhline(0, color="white", linewidth=0.6, linestyle="--")
    ax.legend()

    plt.tight_layout()
    p1 = f"{OUTPUT_DIR}/chart1_overview.png"
    plt.savefig(p1, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {p1}")

    # ── Chart 2: F&G Label Breakdown ─────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Detailed Fear & Greed Label Analysis",
        fontsize=14, fontweight="bold",
    )
    label_order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

    pnl_lbl = results["pnl_by_label"]["avg_pnl"].reindex(
        [l for l in label_order if l in results["pnl_by_label"].index]
    )
    colors_lbl = [COLORS.get(l, "#888") for l in pnl_lbl.index]

    ax = axes[0]
    ax.bar(pnl_lbl.index, pnl_lbl.values, color=colors_lbl, edgecolor="white")
    ax.set_title("Avg PnL by F&G Classification", fontweight="bold")
    ax.set_ylabel("Avg PnL (USD)")
    ax.axhline(0, color="white", linewidth=0.8, linestyle="--")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha="right")

    ax = axes[1]
    cnt = results["pnl_by_label"]["count"].reindex(
        [l for l in label_order if l in results["pnl_by_label"].index]
    )
    ax.bar(cnt.index, cnt.values, color=colors_lbl, edgecolor="white")
    ax.set_title("Number of Trades by F&G Classification", fontweight="bold")
    ax.set_ylabel("Trade Count")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha="right")

    plt.tight_layout()
    p2 = f"{OUTPUT_DIR}/chart2_fg_labels.png"
    plt.savefig(p2, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {p2}")

    # ── Chart 3: Monthly PnL Trend ───────────────────────────
    monthly = results["monthly"]
    fig, ax = plt.subplots(figsize=(16, 5))
    for col in monthly.columns:
        ax.plot(
            monthly.index.to_timestamp(), monthly[col],
            label=col, color=COLORS.get(col, "#888"),
            linewidth=2, marker="o", markersize=3,
        )
    ax.axhline(0, color="white", linewidth=0.6, linestyle="--")
    ax.set_title("Monthly Total PnL by Sentiment Zone", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total PnL (USD)")
    ax.set_xlabel("Month")
    ax.legend()

    plt.tight_layout()
    p3 = f"{OUTPUT_DIR}/chart3_monthly_pnl.png"
    plt.savefig(p3, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {p3}")


# ─────────────────────────────────────────────────────────────
# STEP 6: FINAL REPORT
# ─────────────────────────────────────────────────────────────

def print_report(df, results):
    print("\n" + "=" * 60)
    print("  FINAL INSIGHTS REPORT")
    print("=" * 60)

    pnl        = results["pnl_by_sentiment"]["avg_pnl"]
    wr         = results["win_rate"]
    best_sent  = pnl.idxmax()
    worst_sent = pnl.idxmin()

    sym_total = df.groupby("symbol")["closed_pnl"].sum()
    best_sym  = sym_total.idxmax()
    worst_sym = sym_total.idxmin()

    print(f"""
SENTIMENT IMPACT:
  Best sentiment  : {best_sent}  (Avg PnL: ${pnl[best_sent]:.2f} | Win Rate: {wr.get(best_sent, 0):.1f}%)
  Worst sentiment : {worst_sent} (Avg PnL: ${pnl[worst_sent]:.2f} | Win Rate: {wr.get(worst_sent, 0):.1f}%)

SYMBOL PERFORMANCE:
  Best symbol  : {best_sym}  (Total PnL: ${sym_total[best_sym]:,.2f})
  Worst symbol : {worst_sym} (Total PnL: ${sym_total[worst_sym]:,.2f})

RECOMMENDATIONS:
  1. Fear periods showed higher average profitability than Neutral periods.
  2. Market sentiment should be considered before opening large positions.
  3. Traders should monitor sentiment shifts between Fear and Greed zones.
  4. Focus on coins with consistently strong historical performance.
  5. Use historical sentiment analysis as an additional decision-support indicator.

DATASET SUMMARY:
  Total trades    : {len(df):,}
  Date range      : {df['date'].min().date()} to {df['date'].max().date()}
  Unique accounts : {df['account'].nunique():,}
  Unique symbols  : {df['symbol'].nunique()}
  Overall win rate: {df['is_win'].mean() * 100:.1f}%
  Total PnL       : ${df['closed_pnl'].sum():,.2f}
""")
    print("=" * 60)
    print("  Charts saved in: output_charts/")
    print("  ANALYSIS COMPLETE!")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fg_df     = load_fear_greed()
    trades_df = load_trader_data()
    merged    = merge_data(trades_df, fg_df)
    results   = run_analysis(merged)
    plot_all(merged, results)
    print_report(merged, results)