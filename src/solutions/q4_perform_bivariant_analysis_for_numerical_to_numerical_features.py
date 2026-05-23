"""
Q4: Perform Bivariate Analysis for numerical-to-numerical features.

This script answers:
Q4_i   : Which two numerical features are most strongly correlated, and why?
Q4_ii  : Which numerical features are negatively correlated?
Q4_iii : If the goal is to understand profit, which bivariate checks are most useful?
         Perform them and give clear insights.
Q4_iv  : Look for time effects clues. Mention information about the time relationship
         with any feature.

The script:
1. Loads cleaned.csv from data/processed/
2. Selects numerical features
3. Creates correlation matrix and heatmap
4. Finds strongest positive and negative correlations
5. Performs profit-focused bivariate checks
6. Performs time-based analysis using order_date/year/weeknum where available
7. Saves figures with Q4 sub-question prefixes
8. Saves output tables inside outputs/tables/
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


def save_scatterplot(df, x_col, y_col, prefix):
    """Save scatterplot for two numerical columns."""
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.5)
    plt.title(f"{prefix} Bivariate Analysis: {x_col} vs {y_col}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_{x_col}_vs_{y_col}_scatterplot.png", dpi=300)
    plt.close()


def run_q4_bivariate_numerical():
    print("\nQ4: Perform Bivariate Analysis for numerical-to-numerical features")
    print("=" * 80)

    df = pd.read_csv(CLEANED_FILE)

    # Convert date columns if available
    for col in ["order_date", "ship_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    numerical_cols = df.select_dtypes(include="number").columns.tolist()
    print("\nNumerical features found:")
    print(numerical_cols)

    corr_matrix = df[numerical_cols].corr(numeric_only=True)
    corr_matrix.to_csv(TABLES_DIR / "q4_correlation_matrix.csv")

    # Q4_i / Q4_ii heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Q4_i_Q4_ii Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "Q4_i_Q4_ii_correlation_heatmap.png", dpi=300)
    plt.close()

    # Convert correlation matrix to pair table
    corr_pairs = (
        corr_matrix.where(~pd.DataFrame(True, index=corr_matrix.index, columns=corr_matrix.columns).values)
    )

    pairs = []
    for i, col1 in enumerate(corr_matrix.columns):
        for col2 in corr_matrix.columns[i + 1:]:
            pairs.append({
                "feature_1": col1,
                "feature_2": col2,
                "correlation": corr_matrix.loc[col1, col2],
                "absolute_correlation": abs(corr_matrix.loc[col1, col2])
            })

    pairs_df = pd.DataFrame(pairs).dropna()
    pairs_df = pairs_df.sort_values("absolute_correlation", ascending=False)
    pairs_df.to_csv(TABLES_DIR / "q4_correlation_pairs.csv", index=False)

    strongest_pair = pairs_df.iloc[0]
    negative_pairs = pairs_df[pairs_df["correlation"] < 0].sort_values("correlation")

    # Q4_i strongest pair scatterplot
    save_scatterplot(
        df,
        strongest_pair["feature_1"],
        strongest_pair["feature_2"],
        "Q4_i"
    )

    # Q4_ii negative correlation plots: top 3 strongest negative
    for _, row in negative_pairs.head(3).iterrows():
        save_scatterplot(df, row["feature_1"], row["feature_2"], "Q4_ii")

    # Q4_iii profit-focused checks
    profit_insights = []
    if "profit" in df.columns:
        profit_corr = corr_matrix["profit"].drop("profit", errors="ignore").sort_values(key=abs, ascending=False)
        profit_corr.to_csv(TABLES_DIR / "q4_profit_correlations.csv")

        top_profit_features = profit_corr.head(5).index.tolist()

        for feature in top_profit_features:
            save_scatterplot(df, feature, "profit", "Q4_iii")
            corr_value = profit_corr.loc[feature]
            direction = "positive" if corr_value > 0 else "negative"
            profit_insights.append(
                f"{feature} has a {direction} correlation with profit ({corr_value:.3f})."
            )
    else:
        top_profit_features = []
        profit_corr = pd.Series(dtype=float)

    # Q4_iv time effects
    time_insights = []
    if "order_date" in df.columns:
        df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
        monthly_summary = df.groupby("order_month").agg({
            col: "sum" for col in ["sales", "profit", "quantity", "shipping_cost"] if col in df.columns
        }).reset_index()

        monthly_summary.to_csv(TABLES_DIR / "q4_monthly_time_summary.csv", index=False)

        for metric in ["sales", "profit", "quantity", "shipping_cost"]:
            if metric in monthly_summary.columns:
                plt.figure(figsize=(14, 6))
                sns.lineplot(data=monthly_summary, x="order_month", y=metric, marker="o")
                plt.title(f"Q4_iv Time Effect: Monthly {metric}")
                plt.xticks(rotation=90)
                plt.tight_layout()
                plt.savefig(FIGURES_DIR / f"Q4_iv_monthly_{metric}_trend.png", dpi=300)
                plt.close()

                max_month = monthly_summary.loc[monthly_summary[metric].idxmax(), "order_month"]
                min_month = monthly_summary.loc[monthly_summary[metric].idxmin(), "order_month"]
                time_insights.append(
                    f"Monthly {metric} is highest in {max_month} and lowest in {min_month}."
                )

    elif "year" in df.columns:
        yearly_summary = df.groupby("year").agg({
            col: "sum" for col in ["sales", "profit", "quantity", "shipping_cost"] if col in df.columns
        }).reset_index()

        yearly_summary.to_csv(TABLES_DIR / "q4_yearly_time_summary.csv", index=False)

        for metric in ["sales", "profit", "quantity", "shipping_cost"]:
            if metric in yearly_summary.columns:
                plt.figure(figsize=(9, 5))
                sns.lineplot(data=yearly_summary, x="year", y=metric, marker="o")
                plt.title(f"Q4_iv Time Effect: Yearly {metric}")
                plt.tight_layout()
                plt.savefig(FIGURES_DIR / f"Q4_iv_yearly_{metric}_trend.png", dpi=300)
                plt.close()

                max_year = yearly_summary.loc[yearly_summary[metric].idxmax(), "year"]
                min_year = yearly_summary.loc[yearly_summary[metric].idxmin(), "year"]
                time_insights.append(
                    f"Yearly {metric} is highest in {max_year} and lowest in {min_year}."
                )

    print("\nQ4_i: Which two features are most strongly correlated, and why?")
    print("-" * 80)
    print(
        f"Strongest correlated pair: {strongest_pair['feature_1']} and "
        f"{strongest_pair['feature_2']} with correlation "
        f"{strongest_pair['correlation']:.4f}"
    )
    print("""
Q4_i Explanation:
Correlation measures how strongly two numerical variables move together. The strongest
correlated pair has the highest absolute correlation value. This is important because it
shows which numerical features are most closely related. A strong positive relationship
means both variables tend to increase together, while a strong negative relationship means
one tends to decrease when the other increases.
""")

    print("\nQ4_ii: Also name features that are negatively correlated.")
    print("-" * 80)
    print(negative_pairs[["feature_1", "feature_2", "correlation"]].head(10))
    print("""
Q4_ii Explanation:
Negative correlation means that as one feature increases, the other feature tends to
decrease. This is useful in business analysis because it can reveal trade-offs, such as
higher discounts reducing profit or higher costs reducing profitability.
""")

    print("\nQ4_iii: If your goal is to understand profit, which bivariate checks are most useful?")
    print("-" * 80)
    print("Top profit-related numerical features:")
    print(profit_corr.head(5) if "profit" in df.columns else "Profit column not found.")
    print("\nProfit insights:")
    for insight in profit_insights:
        print("-", insight)
    print("""
Q4_iii Explanation:
To understand profit, the most useful bivariate checks are profit against sales, discount,
quantity, and shipping cost. These checks show whether profit improves with higher sales,
whether discount reduces profitability, whether large quantities are profitable, and whether
shipping cost affects margins. This is important because profit is the main business outcome,
and bivariate analysis helps identify the numerical drivers of profit.
""")

    print("\nQ4_iv: Look for Time Effects Clues.")
    print("-" * 80)
    for insight in time_insights:
        print("-", insight)
    print("""
Q4_iv Explanation:
Time-effect analysis checks whether sales, profit, quantity, or shipping cost changes over
months or years. This is important because business performance may depend on seasonality,
growth trends, or specific high/low periods. Time-based patterns help businesses plan
inventory, marketing, shipping, and sales strategy.
""")

    print("\nQ4 outputs saved:")
    print("- Correlation matrix:", TABLES_DIR / "q4_correlation_matrix.csv")
    print("- Correlation pairs:", TABLES_DIR / "q4_correlation_pairs.csv")
    print("- Figures:", FIGURES_DIR)

    return corr_matrix, pairs_df


if __name__ == "__main__":
    run_q4_bivariate_numerical()
