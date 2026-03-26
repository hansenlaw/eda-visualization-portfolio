# =============================================================================
# Script 01 — Food Bakery Transaction Analysis
# =============================================================================
# Dataset  : food-transactions.csv (100 transactions, pipe-delimited)
#            food.json             (menu catalog: 4 items)
# Output   : outputs/figures/food_*.png  (4 charts)
# =============================================================================

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]


# ---------------------------------------------------------------------------
# Load & parse
# ---------------------------------------------------------------------------
def load_transactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    rows = []
    for _, row in df.iterrows():
        items = json.loads(row["transactions"])
        for item in items:
            rows.append({
                "transaction_id": row["id"],
                "customer_name":  row["name"],
                "area":           row["area"],
                "timestamp":      pd.to_datetime(row["timestamp"]),
                "food_id":        str(item["id"]),
                "food_name":      item["name"],
                "quantity":       item["quantity"],
                "batter_id":      str(item["batter_id"]),
                "topping_id":     str(item["topping_id"]),
            })
    return pd.DataFrame(rows)


def load_menu(path: Path) -> tuple[dict, dict, dict]:
    with open(path, "r") as f:
        menu = json.load(f)
    food_map, batter_map, topping_map = {}, {}, {}
    for item in menu:
        fid = str(item["id"])
        food_map[fid] = {"name": item["name"], "ppu": item["ppu"], "type": item["type"]}
        for b in item["batter"]:
            batter_map[(fid, str(b["id"]))] = {"type": b["type"], "price": b["price"]}
        for t in item["topping"]:
            topping_map[(fid, str(t["id"]))] = {"type": t["type"], "price": t["price"]}
    return food_map, batter_map, topping_map


def enrich(df: pd.DataFrame, food_map, batter_map, topping_map) -> pd.DataFrame:
    df["ppu"]          = df["food_id"].map(lambda x: food_map.get(x, {}).get("ppu", 0))
    df["batter_price"] = df.apply(lambda r: batter_map.get((r["food_id"], r["batter_id"]), {}).get("price", 0), axis=1)
    df["topping_price"]= df.apply(lambda r: topping_map.get((r["food_id"], r["topping_id"]), {}).get("price", 0), axis=1)
    df["unit_price"]   = df["ppu"] + df["batter_price"] + df["topping_price"]
    df["total_price"]  = df["unit_price"] * df["quantity"]
    df["food_type"]    = df["food_id"].map(lambda x: food_map.get(x, {}).get("type", ""))
    df["batter_type"]  = df.apply(lambda r: batter_map.get((r["food_id"], r["batter_id"]), {}).get("type", ""), axis=1)
    df["topping_type"] = df.apply(lambda r: topping_map.get((r["food_id"], r["topping_id"]), {}).get("type", ""), axis=1)
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    total_tx  = df["transaction_id"].nunique()
    total_qty = int(df["quantity"].sum())
    total_rev = df["total_price"].sum()

    print("\n" + "=" * 60)
    print("  FOOD TRANSACTION ANALYSIS — July 2023")
    print("=" * 60)
    print(f"  Transactions     : {total_tx}")
    print(f"  Total line items : {len(df)}")
    print(f"  Total quantity   : {total_qty:,} units")
    print(f"  Total revenue    : ${total_rev:,.2f}")
    print()

    by_food = (
        df.groupby("food_name")
        .agg(line_items=("transaction_id", "count"),
             qty=("quantity", "sum"),
             revenue=("total_price", "sum"))
        .sort_values("revenue", ascending=False)
    )
    by_food["rev_pct"] = (by_food["revenue"] / total_rev * 100).map("{:.1f}%".format)
    print("  Revenue by Food:")
    print(by_food[["qty", "revenue", "rev_pct"]].to_string())
    print()

    by_area = (
        df.groupby("area")
        .agg(transactions=("transaction_id", "nunique"),
             qty=("quantity", "sum"),
             revenue=("total_price", "sum"))
        .sort_values("revenue", ascending=False)
    )
    print("  Revenue by Area:")
    print(by_area.to_string())
    print()

    top_topping = (
        df.groupby("topping_type")["quantity"].sum()
        .sort_values(ascending=False)
        .head(5)
    )
    print("  Top 5 Toppings by Quantity:")
    for t, q in top_topping.items():
        print(f"    {t}: {q}")


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def chart_revenue_by_food(df: pd.DataFrame) -> None:
    by_food = (
        df.groupby("food_name")["total_price"].sum()
        .sort_values(ascending=True)
    )
    total = by_food.sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(by_food.index, by_food.values, color=COLORS[:len(by_food)], edgecolor="white")
    for bar, val in zip(bars, by_food.values):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                f"${val:,.2f}  ({val/total*100:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("Revenue (USD)", fontweight="bold")
    ax.set_title("Revenue by Food Item — July 2023", fontweight="bold", pad=12)
    ax.set_xlim(0, by_food.max() * 1.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "food_01_revenue_by_item.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] food_01_revenue_by_item.png")


def chart_revenue_by_area(df: pd.DataFrame) -> None:
    by_area = (
        df.groupby("area")["total_price"].sum()
        .sort_values(ascending=False)
    )
    total = by_area.sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(by_area.index, by_area.values,
                  color=COLORS[:len(by_area)], edgecolor="white", width=0.55)
    for bar, val in zip(bars, by_area.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 15,
                f"${val:,.0f}\n({val/total*100:.1f}%)",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Revenue (USD)", fontweight="bold")
    ax.set_title("Revenue by City Area — July 2023", fontweight="bold", pad=12)
    ax.set_ylim(0, by_area.max() * 1.22)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "food_02_revenue_by_area.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] food_02_revenue_by_area.png")


def chart_top_toppings(df: pd.DataFrame) -> None:
    top = (
        df.groupby("topping_type")["quantity"].sum()
        .sort_values(ascending=True)
        .tail(10)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#FF9800", edgecolor="white")
    for i, (idx, val) in enumerate(top.items()):
        ax.text(val + 1, i, str(int(val)), va="center", fontsize=9)
    ax.set_xlabel("Total Quantity Ordered", fontweight="bold")
    ax.set_title("Top 10 Toppings by Quantity", fontweight="bold", pad=12)
    ax.set_xlim(0, top.max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "food_03_top_toppings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] food_03_top_toppings.png")


def chart_quantity_pie(df: pd.DataFrame) -> None:
    by_food = df.groupby("food_name")["quantity"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    wedges, texts, autotexts = ax.pie(
        by_food.values,
        labels=by_food.index,
        autopct="%1.1f%%",
        colors=COLORS[:len(by_food)],
        startangle=140,
        pctdistance=0.82,
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax.set_title("Quantity Share by Food Item", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "food_04_quantity_pie.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] food_04_quantity_pie.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    print("\n[START] Food Transaction Analysis")
    print("-" * 40)

    df_raw     = load_transactions(DATA / "food-transactions.csv")
    food_map, batter_map, topping_map = load_menu(DATA / "food.json")
    df         = enrich(df_raw, food_map, batter_map, topping_map)

    print_summary(df)

    print("\n[CHARTS]")
    chart_revenue_by_food(df)
    chart_revenue_by_area(df)
    chart_top_toppings(df)
    chart_quantity_pie(df)

    print(f"\n[DONE]  All charts saved to: {FIG_DIR}\n")


if __name__ == "__main__":
    run()
