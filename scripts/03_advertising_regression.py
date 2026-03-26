# =============================================================================
# Script 03 - Advertising Effectiveness & Sales Forecasting
# =============================================================================
# Dataset  : advertising.csv  (200 rows x 4 columns)
# Output   : outputs/figures/ads_*.png  (4 charts)
# =============================================================================

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "advertising.csv"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[LOAD]  {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"        Nulls: {df.isnull().sum().sum()}")
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  ADVERTISING EDA - SUMMARY")
    print("=" * 60)
    print()
    print("  Descriptive Statistics:")
    print(df.describe().round(2).to_string())
    print()
    corr = df.corr()["Sales"].drop("Sales").round(4)
    print("  Correlation with Sales:")
    for col, val in corr.items():
        print(f"    {col:<12}: {val:.4f}  ({val*100:.1f}%)")


def build_models(df: pd.DataFrame) -> dict:
    y = df["Sales"]
    results = {}

    # 1. Simple LR - TV only
    X_tv = df[["TV"]]
    Xtr, Xte, ytr, yte = train_test_split(X_tv, y, test_size=0.25, random_state=SEED)
    m = LinearRegression().fit(Xtr, ytr)
    yp = m.predict(Xte)
    r2 = r2_score(yte, yp)
    results["simple"] = {
        "model": m, "X_test": Xte, "y_test": yte, "y_pred": yp,
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (len(yte) - 1) / (len(yte) - 1 - 1),
        "rmse": np.sqrt(mean_squared_error(yte, yp)),
        "features": ["TV"],
        "intercept": m.intercept_,
        "coefs": dict(zip(["TV"], m.coef_)),
    }

    # 2. Multiple LR - TV + Radio + Newspaper
    X_all = df[["TV", "Radio", "Newspaper"]]
    Xtr, Xte, ytr, yte = train_test_split(X_all, y, test_size=0.25, random_state=SEED)
    m = LinearRegression().fit(Xtr, ytr)
    yp = m.predict(Xte)
    r2 = r2_score(yte, yp)
    n = len(y); k = 3
    results["multi"] = {
        "model": m, "X_test": Xte, "y_test": yte, "y_pred": yp,
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k - 1),
        "rmse": np.sqrt(mean_squared_error(yte, yp)),
        "features": ["TV", "Radio", "Newspaper"],
        "intercept": m.intercept_,
        "coefs": dict(zip(["TV", "Radio", "Newspaper"], m.coef_)),
    }

    # 3. TV + Radio only
    X2 = df[["TV", "Radio"]]
    Xtr, Xte, ytr, yte = train_test_split(X2, y, test_size=0.25, random_state=SEED)
    m = LinearRegression().fit(Xtr, ytr)
    yp = m.predict(Xte)
    r2 = r2_score(yte, yp)
    k2 = 2
    results["tv_radio"] = {
        "model": m,
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k2 - 1),
        "rmse": np.sqrt(mean_squared_error(yte, yp)),
    }

    return results


def print_model_results(results: dict) -> None:
    s = results["simple"]
    m = results["multi"]
    t = results["tv_radio"]

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    print()
    print("  Simple Linear Regression (TV -> Sales)")
    print(f"    Equation : Sales = {s['intercept']:.4f} + {s['coefs']['TV']:.6f} x TV")
    print(f"    R2       : {s['r2']*100:.2f}%")
    print(f"    RMSE     : {s['rmse']:.4f}")
    print(f"    Example  : TV=300 -> {s['model'].predict([[300]])[0]:.2f} units")
    print()
    print("  Multiple Linear Regression (TV + Radio + Newspaper -> Sales)")
    print(f"    Equation : Sales = {m['intercept']:.4f}")
    for feat, coef in m['coefs'].items():
        print(f"               + {coef:.6f} x {feat}")
    print(f"    R2       : {m['r2']*100:.2f}%")
    print(f"    Adj-R2   : {m['adj_r2']*100:.2f}%")
    print(f"    RMSE     : {m['rmse']:.4f}")
    pred_example = m["model"].predict([[200, 50, 20]])[0]
    print(f"    Example  : TV=200, Radio=50, Newspaper=20 -> {pred_example:.2f} units")
    print()
    print("  TV + Radio Only (benchmark - no Newspaper)")
    print(f"    R2       : {t['r2']*100:.2f}%")
    print(f"    Adj-R2   : {t['adj_r2']*100:.2f}%")
    print(f"    RMSE     : {t['rmse']:.4f}")
    print()
    print("  KEY FINDING: Adding Newspaper barely changes Adj-R2")
    print(f"    TV+Radio       : Adj-R2 = {t['adj_r2']*100:.2f}%")
    print(f"    TV+Radio+News  : Adj-R2 = {m['adj_r2']*100:.2f}%")
    print(f"    Newspaper coef : {m['coefs']['Newspaper']:.6f}  (negligible)")


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def chart_correlation_heatmap(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df.corr().round(2), annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, linewidths=0.5,
                linecolor="white", ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix\nAdvertising Dataset", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ads_01_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] ads_01_correlation_heatmap.png")


def chart_scatter_matrix(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    channels = ["TV", "Radio", "Newspaper"]
    colors   = ["#1565C0", "#E65100", "#388E3C"]
    for ax, ch, col in zip(axes, channels, colors):
        ax.scatter(df[ch], df["Sales"], c=col, alpha=0.45, s=20, edgecolors="none")
        # OLS trend line
        z = np.polyfit(df[ch], df["Sales"], 1)
        x_line = np.linspace(df[ch].min(), df[ch].max(), 200)
        ax.plot(x_line, np.poly1d(z)(x_line), color="black", lw=1.5, linestyle="--")
        ax.set_xlabel(f"{ch} Budget ($)", fontweight="bold")
        ax.set_ylabel("Sales (units)", fontweight="bold")
        ax.set_title(f"{ch} vs Sales\n(r = {df[[ch,'Sales']].corr().iloc[0,1]:.2f})",
                     fontweight="bold")
    fig.suptitle("Advertising Spend vs Sales - Scatter Analysis",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ads_02_scatter_channels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] ads_02_scatter_channels.png")


def chart_simple_regression_fit(df: pd.DataFrame, results: dict) -> None:
    s = results["simple"]
    X_test = s["X_test"]
    y_test = s["y_test"]
    y_pred = s["y_pred"]
    model  = s["model"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Actual vs Predicted
    ax = axes[0]
    ax.scatter(y_test, y_pred, c="#1565C0", alpha=0.6, s=30, edgecolors="white", linewidth=0.3)
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Sales", fontweight="bold")
    ax.set_ylabel("Predicted Sales", fontweight="bold")
    ax.set_title(f"Simple LR - Actual vs Predicted\nR2 = {s['r2']*100:.1f}%", fontweight="bold")
    ax.legend(fontsize=9)

    # Right: Regression line over data
    ax = axes[1]
    ax.scatter(df["TV"], df["Sales"], c="#1565C0", alpha=0.4, s=20, edgecolors="none", label="Data")
    x_line = np.linspace(df["TV"].min(), df["TV"].max(), 300).reshape(-1, 1)
    ax.plot(x_line, model.predict(x_line), color="red", lw=2,
            label=f"y = {model.intercept_:.2f} + {model.coef_[0]:.4f}xTV")
    ax.set_xlabel("TV Budget ($)", fontweight="bold")
    ax.set_ylabel("Sales (units)", fontweight="bold")
    ax.set_title("Simple Linear Regression Fit\nTV Spend -> Sales", fontweight="bold")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ads_03_simple_lr_fit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] ads_03_simple_lr_fit.png")


def chart_model_comparison(results: dict) -> None:
    labels   = ["Simple LR\n(TV only)", "Multi LR\n(TV+Radio+News)", "TV + Radio\n(no Newspaper)"]
    r2_vals  = [results["simple"]["r2"]*100, results["multi"]["r2"]*100, results["tv_radio"]["r2"]*100]
    adj_r2   = [results["simple"]["adj_r2"]*100, results["multi"]["adj_r2"]*100, results["tv_radio"]["adj_r2"]*100]
    rmse_vals= [results["simple"]["rmse"], results["multi"]["rmse"], results["tv_radio"]["rmse"]]

    x = np.arange(3)
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: R2 and Adj-R2
    ax = axes[0]
    ax.bar(x - w/2, r2_vals,  w, label="R2",      color="#1565C0", edgecolor="white")
    ax.bar(x + w/2, adj_r2,   w, label="Adj-R2",  color="#43A047", edgecolor="white")
    for i, (r, a) in enumerate(zip(r2_vals, adj_r2)):
        ax.text(i - w/2, r + 0.3, f"{r:.1f}%", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + w/2, a + 0.3, f"{a:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("R2 vs Adjusted R2 Comparison", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)

    # Panel 2: RMSE
    ax = axes[1]
    colors = ["#FF7043", "#1565C0", "#43A047"]
    bars = ax.bar(labels, rmse_vals, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, rmse_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                f"{val:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("RMSE (sales units)", fontweight="bold")
    ax.set_title("RMSE Comparison\n(lower is better)", fontweight="bold")
    ax.set_ylim(0, max(rmse_vals) * 1.22)
    ax.tick_params(axis="x", labelsize=9)

    fig.suptitle("Model Performance Comparison - Advertising Dataset",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ads_04_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  [SAVED] ads_04_model_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    print("\n[START] Advertising Regression Analysis")
    print("-" * 40)
    df      = load(DATA)
    print_summary(df)
    results = build_models(df)
    print_model_results(results)

    print("\n[CHARTS]")
    chart_correlation_heatmap(df)
    chart_scatter_matrix(df)
    chart_simple_regression_fit(df, results)
    chart_model_comparison(results)

    print(f"\n[DONE]  All charts saved to: {FIG_DIR}\n")


if __name__ == "__main__":
    run()
