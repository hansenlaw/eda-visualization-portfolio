# =============================================================================
# Script 02 — Online Retail EDA & Visualisation
# =============================================================================
# Dataset  : Online Retail Data.csv  (461,773 rows × 7 columns)
# Output   : outputs/figures/retail_*.png  (5 charts)
# =============================================================================

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "Online Retail Data.csv"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data loading & cleaning
# ---------------------------------------------------------------------------
def load_and_clean(path: Path) -> pd.DataFrame:
    print("[LOAD]  Reading Online Retail Data.csv …")
    df = pd.read_csv(path)
    raw_rows = len(df)
    print(f"        Raw shape: {df.shape}")

    # 1. Drop rows with missing product_name
    df = df[~df["product_name"].isna()]

    # 2. Normalise product_name to lowercase
    df["product_name"] = df["product_name"].str.lower()

    # 3. Remove test / dummy products
    df = df[
        (~df["product_code"].str.lower().str.contains("test", na=False)) &
        (~df["product_name"].str.contains("test ", na=False))
    ]

    # 4. customer_id → string (preserve NaN-coded IDs safely)
    df["customer_id"] = df["customer_id"].astype(str)

    # 5. Convert all quantities to absolute values
    #    Negative quantities exist for returns; we use abs() to measure volume.
    #    Order status (cancelled/delivered) is determined by order_id prefix instead.
    df["quantity"] = df["quantity"].abs()

    # 6. Derived columns
    df["date"]         = pd.to_datetime(df["order_date"]).dt.date
    df["month"]        = pd.to_datetime(df["order_date"]).dt.to_period("M")
    df["amount"]       = df["quantity"] * df["price"]
    df["order_status"] = np.where(df["order_id"].str[:1] == "C", "cancelled", "delivered")

    # 7. Remove negative / zero prices
    df = df[df["price"] > 0]

    # 8. Remove statistical outliers (Z-score < 3 on quantity and amount)
    df = df[(np.abs(stats.zscore(df[["quantity", "amount"]])) < 3).all(axis=1)]
    df = df.reset_index(drop=True)

    removed = raw_rows - len(df)
    print(f"        Clean shape: {df.shape}  ({removed:,} rows removed)")
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    total_orders  = df["order_id"].nunique()
    total_revenue = df["amount"].sum()

    print("\n" + "=" * 60)
    print("  ONLINE RETAIL EDA — 2010")
    print("=" * 60)
    print(f"  Clean records     : {len(df):,}")
    print(f"  Unique orders     : {total_orders:,}")
    print(f"  Total revenue     : ${total_revenue:,.2f}")
    print(f"  Date range        : {df['date'].min()} to {df['date'].max()}")
    print()

    status = (
        df.groupby("order_status")
        .agg(order_cnt=("order_id", "nunique"), total_amount=("amount", "sum"))
        .reset_index()
    )
    status["amount_pct"] = (status["total_amount"] / total_revenue * 100).round(2)
    print("  Order Status Summary:")
    print(status.to_string(index=False))
    print()

    top_month = (
        df.groupby("month")
        .agg(orders=("order_id", "nunique"))
        .reset_index()
        .nlargest(3, "orders")
    )
    top_month["month"] = top_month["month"].astype(str)
    print("  Top 3 Months by Order Count:")
    print(top_month.to_string(index=False))
    print()

    print("  Correlation Matrix (numeric columns):")
    num_cols = ["quantity", "price", "amount"]
    print(df[num_cols].corr().round(4).to_string())


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def chart_order_status_bar(df: pd.DataFrame) -> None:
    summary = df.groupby("order_status").agg(
        order_cnt=("order_id", "nunique")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#E53935", "#43A047"]
    bars = ax.bar(summary["order_status"], summary["order_cnt"],
                  color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, summary["order_cnt"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 50,
                f"{val:,}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xlabel("Order Status", fontweight="bold")
    ax.set_ylabel("Number of Unique Orders", fontweight="bold")
    ax.set_title("Delivered vs Cancelled Orders — 2010", fontweight="bold", pad=12)
    ax.set_ylim(0, summary["order_cnt"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_01_order_status.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_01_order_status.png")


def chart_tea_histogram(df: pd.DataFrame) -> None:
    df_tea = df[df["product_name"].str.contains("tea", na=False)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df_tea["amount"], bins=80, color="#2196F3", edgecolor="white", linewidth=0.3)
    ax.axvline(df_tea["amount"].mean(), color="red", linestyle="--", linewidth=1.5,
               label=f"Mean: ${df_tea['amount'].mean():.2f}")
    ax.axvline(df_tea["amount"].median(), color="orange", linestyle="--", linewidth=1.5,
               label=f"Median: ${df_tea['amount'].median():.2f}")
    ax.set_xlabel("Transaction Amount (USD)", fontweight="bold")
    ax.set_ylabel("Frequency", fontweight="bold")
    ax.set_title("Tea Product — Transaction Amount Distribution", fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_02_tea_histogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_02_tea_histogram.png")


def chart_orders_over_time(df: pd.DataFrame) -> None:
    date_summary = (
        df.groupby("date")
        .agg(order_cnt=("order_id", "nunique"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(range(len(date_summary)), date_summary["order_cnt"],
            color="#1565C0", linewidth=1.2, alpha=0.85)
    ax.fill_between(range(len(date_summary)), date_summary["order_cnt"],
                    alpha=0.15, color="#1565C0")
    # Mark peak
    peak_idx = date_summary["order_cnt"].idxmax()
    ax.annotate(
        f"Peak: {date_summary.loc[peak_idx,'order_cnt']} orders\n({date_summary.loc[peak_idx,'date']})",
        xy=(peak_idx, date_summary.loc[peak_idx, "order_cnt"]),
        xytext=(peak_idx - 30, date_summary.loc[peak_idx, "order_cnt"] + 15),
        arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=8,
    )
    # Monthly x-tick markers
    tick_positions, tick_labels = [], []
    month_starts = date_summary[date_summary["date"].apply(lambda d: d.day == 1)]
    for _, row in month_starts.iterrows():
        tick_positions.append(row.name)
        tick_labels.append(str(row["date"])[:7])
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Date", fontweight="bold")
    ax.set_ylabel("Unique Orders per Day", fontweight="bold")
    ax.set_title("Daily Order Volume — Online Retail 2010", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_03_orders_timeline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_03_orders_timeline.png")


def chart_revenue_pie(df: pd.DataFrame) -> None:
    summary = df.groupby("order_status").agg(total_amount=("amount", "sum")).reset_index()
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        summary["total_amount"],
        labels=summary["order_status"],
        autopct="%1.2f%%",
        startangle=90,
        colors=["#E53935", "#43A047"],
        pctdistance=0.80,
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax.set_title("Revenue Share: Delivered vs Cancelled Orders", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_04_revenue_pie.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_04_revenue_pie.png")


def chart_tea_scatter(df: pd.DataFrame) -> None:
    df_tea = df[df["product_name"].str.contains("tea", na=False)]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df_tea["quantity"], df_tea["amount"],
               c="#1565C0", alpha=0.3, s=15, edgecolors="none")
    ax.set_xlabel("Quantity", fontweight="bold")
    ax.set_ylabel("Transaction Amount (USD)", fontweight="bold")
    ax.set_title("Tea Products — Quantity vs Amount", fontweight="bold", pad=12)
    ax.set_xlim(0, df_tea["quantity"].quantile(0.99) * 1.05)
    ax.set_ylim(0, df_tea["amount"].quantile(0.99) * 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_05_tea_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_05_tea_scatter.png")


def chart_correlation_heatmap(df: pd.DataFrame) -> None:
    num_cols = ["quantity", "price", "amount"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues",
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Numeric Variables", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retail_06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] retail_06_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    print("\n[START] Online Retail EDA")
    print("-" * 40)
    df = load_and_clean(DATA)
    print_summary(df)

    print("\n[CHARTS]")
    chart_order_status_bar(df)
    chart_tea_histogram(df)
    chart_orders_over_time(df)
    chart_revenue_pie(df)
    chart_tea_scatter(df)
    chart_correlation_heatmap(df)

    print(f"\n[DONE]  All charts saved to: {FIG_DIR}\n")


if __name__ == "__main__":
    run()
