# EDA & Visualisation Portfolio

Three real-world datasets. Three complete analysis pipelines. 14 charts. All reproducible from a single `pip install` and three script runs.

Each project starts from raw, messy data and goes all the way to cleaned records, statistical findings, and publication-quality charts. The food dataset buried item data inside JSON arrays embedded in CSV cells. The retail dataset needed a proper multi-step cleaning pipeline across 461K rows before any analysis was possible. The advertising dataset was clean but the interesting story turned out to be *which channel doesn't actually help*.

---

## Projects at a glance

| | Dataset | Records | What made it interesting |
|---|---|---|---|
| **Food Bakery** | `food-transactions.csv` + `food.json` | 100 transactions → 244 line items | Nested JSON inside CSV rows — had to explode and enrich before a single number could be calculated |
| **Online Retail** | `Online Retail Data.csv` | 461,773 raw → 455,496 clean | 8-step cleaning pipeline; cancellations, Z-score outlier removal, derived columns |
| **Advertising** | `advertising.csv` | 200 campaigns | Linear regression feature selection — the two-channel model beats the three-channel model |

---

## Run

```bash
pip install -r requirements.txt

python scripts/01_food_analysis.py
python scripts/02_retail_eda.py
python scripts/03_advertising_regression.py
```

14 charts land in `outputs/figures/`. Scripts are fully independent — any order works, and running them more than once is safe.

---

## Repository structure

```
├── advertising.csv                   TV/Radio/Newspaper spend vs Sales (200 rows, no nulls)
├── food-transactions.csv             100 bakery transactions, pipe-delimited, JSON payload per row
├── food.json                         Menu catalog — 4 items with batter & topping pricing
├── Online Retail Data.csv            UK e-commerce orders, Jan–Dec 2010 (461,773 rows)
│
├── EDA and Visualization.ipynb       Original exploratory notebook (food + retail)
├── Linear_regression.ipynb           Original exploratory notebook (advertising regression)
│
├── scripts/
│   ├── 01_food_analysis.py           Parses nested JSON, enriches with menu pricing, 4 charts
│   ├── 02_retail_eda.py              Multi-step cleaning pipeline, EDA, 6 charts
│   └── 03_advertising_regression.py  Correlation analysis, 3 regression models, 4 charts
│
├── outputs/
│   └── figures/                      All 14 charts (auto-created on first run)
│
└── requirements.txt
```

---

## Key findings

**Food Bakery — July 2023**

- $5,279.05 total revenue from 100 transactions and 1,337 units sold
- Pizza leads by revenue at 43.9% ($2,318.25), even though Sweet Martabak sold more units (376 vs 365) — the $5.05 base price vs $3.55 makes the difference
- Bogor leads all four cities at $1,547.05, running 35.6% ahead of Bandung with the exact same transaction count (25 each)
- Chocolate is the runaway favourite topping at 220 units — nearly double second place

**Online Retail — 2010**

- Cleaned from 461,773 rows to 455,496 across 8 pipeline steps (6,277 rows removed)
- Order fulfilment is strong: 97.77% of revenue ($6.93M) came from delivered orders; cancellations account for just 2.23% ($158K)
- Q4 surge is real — November 2010 hit 2,967 unique orders, 23.9% above October and 54.9% above September
- Quantity drives transaction value more than price does (r = 0.61 vs 0.34)

**Advertising Regression**

- TV has a 90.1% correlation with Sales before any model is even built
- Simple LR on TV alone already reaches R² = 79.72%
- Adding Radio and Newspaper brings it to R² = 91.16%, Adj-R² = 91.02%
- Dropping Newspaper and keeping just TV + Radio actually *improves* Adj-R² to 91.24% — because the Newspaper coefficient is 0.004, meaning $1,000 in newspaper spend is expected to add 0.004 sales units

---

## Charts

**Advertising — Model Comparison**

![Model comparison](outputs/figures/ads_04_model_comparison.png)

**Online Retail — Daily Order Volume**

![Orders timeline](outputs/figures/retail_03_orders_timeline.png)

**Food Bakery — Revenue by City**

![Revenue by area](outputs/figures/food_02_revenue_by_area.png)

---

## Stack

Python 3.9+ · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · SciPy
