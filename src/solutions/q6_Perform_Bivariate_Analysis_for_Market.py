"""
Q6: Perform Bivariate Analysis for Market features against Region, Category, and Country.

This script answers:
Q6_i   : Is Market not randomly spread across all Regions?
Q6_ii  : Which country has negligible office supply orders?
Q6_iii : What are the most useful insights?

The script:
1. Loads cleaned.csv from data/processed/
2. Analyzes Market against Region, Category, and Country
3. Saves plots with Q6 sub-question prefixes
4. Saves summary tables inside outputs/tables/
5. Prints detailed explanations with Q6_i, Q6_ii, and Q6_iii prefixes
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


def save_heatmap(crosstab_df, prefix, title):
    plt.figure(figsize=(14, 8))
    sns.heatmap(crosstab_df, annot=True, fmt=".1f", cmap="Blues")
    plt.title(f"{prefix}: {title}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_{title.lower().replace(' ', '_')}_heatmap.png", dpi=300)
    plt.close()


def save_countplot(df, x_col, hue_col, prefix, title, top_n=None):
    plot_df = df.copy()

    if top_n and x_col in plot_df.columns:
        top_values = plot_df[x_col].value_counts().head(top_n).index
        plot_df = plot_df[plot_df[x_col].isin(top_values)]

    plt.figure(figsize=(14, 7))
    sns.countplot(data=plot_df, x=x_col, hue=hue_col)
    plt.title(f"{prefix}: {title}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_{title.lower().replace(' ', '_')}_countplot.png", dpi=300)
    plt.close()


def run_q6_bivariate_market_analysis():
    print("\nQ6: Bivariate Analysis for Market features against Region, Category, and Country")
    print("=" * 90)

    df = pd.read_csv(CLEANED_FILE)

    required_cols = ["market", "region", "category", "country"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for Q6: {missing_cols}")

    # Q6_i: Market vs Region
    market_region_counts = pd.crosstab(df["market"], df["region"])
    market_region_pct = pd.crosstab(df["market"], df["region"], normalize="index") * 100

    market_region_counts.to_csv(TABLES_DIR / "q6_i_market_vs_region_counts.csv")
    market_region_pct.to_csv(TABLES_DIR / "q6_i_market_vs_region_percentage.csv")

    save_heatmap(market_region_pct, "Q6_i", "Market vs Region Percentage")
    save_countplot(df, "market", "region", "Q6_i", "Market vs Region Distribution")

    # Identify whether market is randomly spread
    max_region_share_by_market = market_region_pct.max(axis=1).sort_values(ascending=False)
    non_random_markets = max_region_share_by_market[max_region_share_by_market >= 50]

    # Q6_ii: Country with negligible Office Supplies orders
    office_df = df[df["category"].str.lower() == "office supplies"].copy()
    country_office_counts = (
        office_df.groupby("country")
        .size()
        .reset_index(name="office_supplies_orders")
        .sort_values("office_supplies_orders", ascending=True)
    )

    total_country_counts = (
        df.groupby("country")
        .size()
        .reset_index(name="total_orders")
    )

    country_office_summary = country_office_counts.merge(total_country_counts, on="country", how="right")
    country_office_summary["office_supplies_orders"] = country_office_summary["office_supplies_orders"].fillna(0).astype(int)
    country_office_summary["office_supplies_percentage"] = (
        country_office_summary["office_supplies_orders"] / country_office_summary["total_orders"] * 100
    ).round(2)

    country_office_summary = country_office_summary.sort_values(
        ["office_supplies_orders", "office_supplies_percentage"], ascending=True
    )
    country_office_summary.to_csv(TABLES_DIR / "q6_ii_country_office_supplies_summary.csv", index=False)

    negligible_countries = country_office_summary[
        (country_office_summary["office_supplies_orders"] <= 2)
        | (country_office_summary["office_supplies_percentage"] <= 1)
    ]

    if len(negligible_countries) > 0:
        negligible_country_answer = negligible_countries.iloc[0]["country"]
    else:
        negligible_country_answer = country_office_summary.iloc[0]["country"]

    top_low_office = country_office_summary.head(20)

    plt.figure(figsize=(14, 7))
    sns.barplot(data=top_low_office, x="country", y="office_supplies_orders")
    plt.title("Q6_ii: Countries with Lowest Office Supplies Orders")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Q6_ii_countries_with_lowest_office_supplies_orders.png", dpi=300)
    plt.close()

    # Q6_iii: Useful insights - Market vs Category and Market vs Country
    market_category_counts = pd.crosstab(df["market"], df["category"])
    market_category_pct = pd.crosstab(df["market"], df["category"], normalize="index") * 100
    market_category_counts.to_csv(TABLES_DIR / "q6_iii_market_vs_category_counts.csv")
    market_category_pct.to_csv(TABLES_DIR / "q6_iii_market_vs_category_percentage.csv")

    save_heatmap(market_category_pct, "Q6_iii", "Market vs Category Percentage")
    save_countplot(df, "market", "category", "Q6_iii", "Market vs Category Distribution")

    top_countries = df["country"].value_counts().head(15).index
    market_country_counts = pd.crosstab(
        df[df["country"].isin(top_countries)]["market"],
        df[df["country"].isin(top_countries)]["country"]
    )
    market_country_pct = pd.crosstab(
        df[df["country"].isin(top_countries)]["market"],
        df[df["country"].isin(top_countries)]["country"],
        normalize="index"
    ) * 100

    market_country_counts.to_csv(TABLES_DIR / "q6_iii_market_vs_top_country_counts.csv")
    market_country_pct.to_csv(TABLES_DIR / "q6_iii_market_vs_top_country_percentage.csv")

    save_heatmap(market_country_pct, "Q6_iii", "Market vs Top Countries Percentage")

    dominant_category_by_market = market_category_pct.idxmax(axis=1)
    dominant_category_share = market_category_pct.max(axis=1).round(2)

    print("\nQ6_i: Is Market not randomly spread across all Regions?")
    print("-" * 90)
    print("Highest region share within each market:")
    print(max_region_share_by_market.round(2))
    print("""
Q6_i Explanation:
Market was compared against Region using cross-tabulation and percentage heatmaps.
If each market were randomly spread across all regions, the percentages would be more
evenly distributed. However, when one region takes a very high share within a market,
it shows that market and region are structurally connected rather than randomly spread.
This is important because regional performance should be interpreted within market context.
""")

    print("\nQ6_ii: Which country has negligible Office Supplies orders?")
    print("-" * 90)
    print("Country with negligible Office Supplies orders:", negligible_country_answer)
    print("\nLowest Office Supplies countries:")
    print(country_office_summary.head(10))
    print("""
Q6_ii Explanation:
Office Supplies orders were filtered from the Category column and then counted by Country.
Countries with very low Office Supplies order counts or very low Office Supplies percentage
are considered negligible. This is important because low category presence may indicate
weak demand, limited availability, or geographic/category imbalance.
""")

    print("\nQ6_iii: What are the most useful insights?")
    print("-" * 90)
    print("Dominant category by market:")
    for market in dominant_category_by_market.index:
        print(f"- {market}: {dominant_category_by_market[market]} ({dominant_category_share[market]}%)")
    print("""
Q6_iii Explanation:
The most useful insights come from comparing Market with Region, Category, and Country.
Market vs Region shows geographic structure. Market vs Category shows product preference
differences across markets. Market vs Country shows which countries dominate each market.
These insights are important because business strategy, inventory planning, shipping,
and marketing should be adjusted by market rather than assuming all markets behave the same.
""")

    print("\nQ6 outputs saved:")
    print("- Figures:", FIGURES_DIR)
    print("- Tables:", TABLES_DIR)

    return {
        "market_region_counts": market_region_counts,
        "market_region_pct": market_region_pct,
        "country_office_summary": country_office_summary,
        "market_category_pct": market_category_pct,
        "market_country_pct": market_country_pct
    }


if __name__ == "__main__":
    run_q6_bivariate_market_analysis()
