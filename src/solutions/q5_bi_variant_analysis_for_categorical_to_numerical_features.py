"""
Q5: Perform Bi-variant Analysis for categorical-to-numerical features.

This script answers:
Q5_i   : Profit by Category - Which category has the highest median profit?
         Which has the lowest? Which category shows the widest spread/largest IQR
         in Profit? What does that suggest about profit consistency?
Q5_ii  : Sales by Category - Which category has the highest median sales?
         Does it also have the highest median profit?
Q5_iii : Profit by Segment - Which segment has the highest median profit?
         Which segment has the most negative/low profit outliers?
Q5_iv  : Sales by Segment - Which segment has the highest median sales?
         Is the profit pattern consistent with sales?

The script:
1. Loads cleaned.csv from data/processed/
2. Performs categorical-to-numerical bivariate analysis
3. Saves plots with Q5 sub-question prefixes
4. Saves summary tables inside outputs/tables/
5. Prints detailed explanations with Q5_i, Q5_ii, Q5_iii, and Q5_iv prefixes
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parents[2]
CLEANED_FILE = BASE_DIR / "data" / "processed" / "cleaned.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def save_boxplot(df, x_col, y_col, prefix):
    """Save boxplot using question prefix."""
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x=x_col, y=y_col)
    plt.title(f"{prefix}: {y_col.title()} by {x_col.title()}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_{y_col}_by_{x_col}_boxplot.png", dpi=300)
    plt.close()


def save_median_barplot(summary_df, x_col, y_col, prefix):
    """Save median barplot using question prefix."""
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary_df, x=x_col, y=y_col)
    plt.title(f"{prefix}: {y_col.replace('_', ' ').title()} by {x_col.title()}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_{y_col}_by_{x_col}_barplot.png", dpi=300)
    plt.close()


def run_q5_bivariate_categorical_numerical():
    print("\nQ5: Bi-variant Analysis for categorical-to-numerical features")
    print("=" * 80)

    df = pd.read_csv(CLEANED_FILE)

    required_cols = ["category", "segment", "profit", "sales"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for Q5: {missing_cols}")

    # Q5_i: Profit by Category
    category_profit = (
        df.groupby("category")["profit"]
        .agg(
            median_profit="median",
            mean_profit="mean",
            min_profit="min",
            max_profit="max",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            count="count"
        )
        .reset_index()
    )
    category_profit["iqr_profit"] = category_profit["q3"] - category_profit["q1"]
    category_profit.to_csv(TABLES_DIR / "q5_i_profit_by_category_summary.csv", index=False)

    highest_median_profit_category = category_profit.loc[
        category_profit["median_profit"].idxmax(), "category"
    ]
    lowest_median_profit_category = category_profit.loc[
        category_profit["median_profit"].idxmin(), "category"
    ]
    widest_iqr_profit_category = category_profit.loc[
        category_profit["iqr_profit"].idxmax(), "category"
    ]

    save_boxplot(df, "category", "profit", "Q5_i")
    save_median_barplot(category_profit, "category", "median_profit", "Q5_i")

    # Q5_ii: Sales by Category
    category_sales = (
        df.groupby("category")["sales"]
        .agg(
            median_sales="median",
            mean_sales="mean",
            min_sales="min",
            max_sales="max",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            count="count"
        )
        .reset_index()
    )
    category_sales["iqr_sales"] = category_sales["q3"] - category_sales["q1"]
    category_sales.to_csv(TABLES_DIR / "q5_ii_sales_by_category_summary.csv", index=False)

    highest_median_sales_category = category_sales.loc[
        category_sales["median_sales"].idxmax(), "category"
    ]
    same_category_sales_profit = highest_median_sales_category == highest_median_profit_category

    save_boxplot(df, "category", "sales", "Q5_ii")
    save_median_barplot(category_sales, "category", "median_sales", "Q5_ii")

    # Q5_iii: Profit by Segment
    segment_profit = (
        df.groupby("segment")["profit"]
        .agg(
            median_profit="median",
            mean_profit="mean",
            min_profit="min",
            max_profit="max",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            count="count"
        )
        .reset_index()
    )
    segment_profit["iqr_profit"] = segment_profit["q3"] - segment_profit["q1"]

    q1_profit = df["profit"].quantile(0.25)
    q3_profit = df["profit"].quantile(0.75)
    iqr_profit = q3_profit - q1_profit
    lower_bound_profit = q1_profit - 1.5 * iqr_profit

    low_profit_outliers = df[df["profit"] < lower_bound_profit]
    low_outlier_counts = (
        low_profit_outliers.groupby("segment")["profit"]
        .count()
        .reset_index(name="low_profit_outlier_count")
    )

    segment_profit = segment_profit.merge(low_outlier_counts, on="segment", how="left")
    segment_profit["low_profit_outlier_count"] = (
        segment_profit["low_profit_outlier_count"].fillna(0).astype(int)
    )
    segment_profit.to_csv(TABLES_DIR / "q5_iii_profit_by_segment_summary.csv", index=False)

    highest_median_profit_segment = segment_profit.loc[
        segment_profit["median_profit"].idxmax(), "segment"
    ]
    most_low_profit_outlier_segment = segment_profit.loc[
        segment_profit["low_profit_outlier_count"].idxmax(), "segment"
    ]

    save_boxplot(df, "segment", "profit", "Q5_iii")
    save_median_barplot(segment_profit, "segment", "median_profit", "Q5_iii")

    # Q5_iv: Sales by Segment
    segment_sales = (
        df.groupby("segment")["sales"]
        .agg(
            median_sales="median",
            mean_sales="mean",
            min_sales="min",
            max_sales="max",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            count="count"
        )
        .reset_index()
    )
    segment_sales["iqr_sales"] = segment_sales["q3"] - segment_sales["q1"]
    segment_sales.to_csv(TABLES_DIR / "q5_iv_sales_by_segment_summary.csv", index=False)

    highest_median_sales_segment = segment_sales.loc[
        segment_sales["median_sales"].idxmax(), "segment"
    ]
    same_segment_sales_profit = highest_median_sales_segment == highest_median_profit_segment

    save_boxplot(df, "segment", "sales", "Q5_iv")
    save_median_barplot(segment_sales, "segment", "median_sales", "Q5_iv")

    print("\nQ5_i: Profit by Category")
    print("-" * 80)
    print("Highest median profit category:", highest_median_profit_category)
    print("Lowest median profit category:", lowest_median_profit_category)
    print("Category with widest profit IQR:", widest_iqr_profit_category)
    print("""
Q5_i Explanation:
Profit by Category was analyzed using median profit and IQR. Median profit identifies the
typical profit level for each category, while IQR measures the spread of the middle 50% of
profit values. The category with the widest IQR has less consistent profit because its profit
values vary more widely. This is important because a category can have good sales but still
show unstable profitability.
""")

    print("\nQ5_ii: Sales by Category")
    print("-" * 80)
    print("Highest median sales category:", highest_median_sales_category)
    print("Does it also have the highest median profit?:", same_category_sales_profit)
    print("""
Q5_ii Explanation:
Sales by Category was analyzed to identify which product category typically generates the
highest sales. This was compared with median profit because high sales do not always mean
high profit. Discounts, shipping cost, and product margins can reduce profit even when sales
are high. This is important because business decisions should focus on profitable sales, not
only revenue.
""")

    print("\nQ5_iii: Profit by Segment")
    print("-" * 80)
    print("Highest median profit segment:", highest_median_profit_segment)
    print("Segment with most negative/low profit outliers:", most_low_profit_outlier_segment)
    print("""
Q5_iii Explanation:
Profit by Segment was analyzed to understand which customer segment is typically more
profitable. Negative/low profit outliers were checked using the IQR method because they
represent unusually poor profit transactions. This is important because a segment may have
acceptable median profit but still contain many loss-making orders that need further
business attention.
""")

    print("\nQ5_iv: Sales by Segment")
    print("-" * 80)
    print("Highest median sales segment:", highest_median_sales_segment)
    print("Is the profit pattern consistent with sales?:", same_segment_sales_profit)
    print("""
Q5_iv Explanation:
Sales by Segment was analyzed and compared with Profit by Segment. If the segment with
highest median sales is not the same as the segment with highest median profit, then sales
and profit patterns are not fully consistent. This is important because higher revenue does
not always translate into higher profitability.
""")

    print("\nQ5 outputs saved:")
    print("- Figures:", FIGURES_DIR)
    print("- Tables:", TABLES_DIR)

    return {
        "category_profit": category_profit,
        "category_sales": category_sales,
        "segment_profit": segment_profit,
        "segment_sales": segment_sales
    }


if __name__ == "__main__":
    run_q5_bivariate_categorical_numerical()
