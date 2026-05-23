"""
Q3: Perform Univariate Analysis across all categorical features.

This script answers:
Q3_i   : Which features seem inaccurate and are not useful as categorical insights directly?
Q3_ii  : What is the issue with treating customer_name as a categorical feature for modeling?
Q3_iii : Is the Category distribution balanced or skewed? Give a 1-line reason.
Q3_iv  : In Country, does one country dominate strongly? What does that imply about geographic bias?
Q3_v   : Is the City dataset concentrated in a few cities or spread out?

The script:
1. Loads cleaned.csv from data/processed/
2. Selects all categorical features
3. Creates count plots with Q3 sub-question prefixes
4. Saves categorical summary as q3_categorical_summary.csv
5. Prints detailed explanation/write-up for every Q3 section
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


def save_top_countplot(df, column, prefix, top_n=20):
    """Save top category countplot for a categorical column."""
    top_values = df[column].value_counts().head(top_n)

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_values.values, y=top_values.index)
    plt.title(f"{prefix} Count Plot for {column}")
    plt.xlabel("Count")
    plt.ylabel(column)
    plt.tight_layout()

    safe_col = column.replace(" ", "_").replace("/", "_")
    plt.savefig(FIGURES_DIR / f"{prefix}_{safe_col}_countplot.png", dpi=300)
    plt.close()


def run_q3_univariate_categorical():
    print("\nQ3: Perform Univariate Analysis across all categorical features")
    print("=" * 75)

    df = pd.read_csv(CLEANED_FILE)

    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    print("\nCategorical features found:")
    print(categorical_cols)

    summary_rows = []

    for col in categorical_cols:
        value_counts = df[col].value_counts(dropna=False)
        top_category = value_counts.index[0]
        top_count = value_counts.iloc[0]
        top_percentage = round((top_count / len(df)) * 100, 2)

        summary_rows.append({
            "feature": col,
            "unique_values": df[col].nunique(dropna=False),
            "top_category": top_category,
            "top_count": top_count,
            "top_percentage": top_percentage
        })

        # General categorical plot for all categorical features
        save_top_countplot(df, col, "Q3_all_categorical_features", top_n=20)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = TABLES_DIR / "q3_categorical_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Q3_i: inaccurate / not useful directly
    not_useful_features = []
    for _, row in summary_df.iterrows():
        feature = row["feature"].lower()
        if (
            "id" in feature
            or "name" in feature
            or row["unique_values"] > 100
            or feature in ["product_name", "customer_name", "order_id", "product_id", "customer_id"]
        ):
            not_useful_features.append(row["feature"])

    # Q3_ii: customer name issue
    customer_name_col = None
    for col in categorical_cols:
        if col.lower() in ["customer_name", "customer.name"]:
            customer_name_col = col
            break

    # Q3_iii: category balance/skew
    category_col = None
    for col in categorical_cols:
        if col.lower() == "category":
            category_col = col
            break

    category_comment = "Category column not found."
    if category_col:
        category_counts = df[category_col].value_counts()
        category_top_pct = round((category_counts.iloc[0] / len(df)) * 100, 2)
        category_min_pct = round((category_counts.iloc[-1] / len(df)) * 100, 2)
        category_comment = (
            f"The Category distribution is skewed because the largest category contributes "
            f"{category_top_pct}% of records while the smallest contributes {category_min_pct}%."
        )
        save_top_countplot(df, category_col, "Q3_iii", top_n=10)

    # Q3_iv: country dominance
    country_col = None
    for col in categorical_cols:
        if col.lower() == "country":
            country_col = col
            break

    country_comment = "Country column not found."
    if country_col:
        country_counts = df[country_col].value_counts()
        country_top = country_counts.index[0]
        country_top_pct = round((country_counts.iloc[0] / len(df)) * 100, 2)
        dominance = "does dominate strongly" if country_top_pct >= 30 else "does not dominate strongly"
        country_comment = (
            f"{country_top} {dominance}, contributing {country_top_pct}% of all records. "
            f"This implies the dataset may have geographic bias toward {country_top}."
        )
        save_top_countplot(df, country_col, "Q3_iv", top_n=20)

    # Q3_v: city concentration/spread
    city_col = None
    for col in categorical_cols:
        if col.lower() == "city":
            city_col = col
            break

    city_comment = "City column not found."
    if city_col:
        city_counts = df[city_col].value_counts()
        top_10_city_pct = round((city_counts.head(10).sum() / len(df)) * 100, 2)
        city_comment = (
            f"The City dataset is spread out across many cities, but the top 10 cities account for "
            f"{top_10_city_pct}% of records, showing some concentration in leading cities."
        )
        save_top_countplot(df, city_col, "Q3_v", top_n=20)

    print("\nQ3_i: Which features seem inaccurate and are not useful as categorical insights directly?")
    print("-" * 75)
    print("Features not useful directly as categorical insights:", not_useful_features)
    print("""
Q3_i Explanation:
High-cardinality fields such as IDs, names, and product descriptions are not useful directly
as categorical insight features because they contain too many unique values. They are better
used as identifiers or lookup fields, not as direct categories for business comparison.
This step is important because categorical EDA should focus on meaningful business groups
such as category, segment, region, market, country, ship mode, and order priority.
""")

    print("\nQ3_ii: What is the issue with treating customer_name as a categorical feature for modeling?")
    print("-" * 75)
    if customer_name_col:
        print(f"Customer name column found: {customer_name_col}")
        print(f"Unique customer names: {df[customer_name_col].nunique()}")
    print("""
Q3_ii Explanation:
Customer name should not be treated as a normal categorical modeling feature because it has
high cardinality and identifies individual people rather than general customer behavior.
Using customer_name directly can cause overfitting, increase dimensionality after encoding,
and reduce model generalization. It is better to use customer-level aggregated features,
such as total orders, total sales, average profit, or customer segment.
""")

    print("\nQ3_iii: Is the Category distribution balanced or skewed? Give a 1-line reason.")
    print("-" * 75)
    print(category_comment)
    print("""
Q3_iii Explanation:
Category distribution is checked to understand whether product categories are equally
represented. This is important because an imbalanced category distribution can make analysis
and modeling biased toward the dominant category.
""")

    print("\nQ3_iv: In Country, does one country dominate strongly? What does that imply about geographic bias?")
    print("-" * 75)
    print(country_comment)
    print("""
Q3_iv Explanation:
Country distribution is checked to identify geographic dominance. If one country has a very
large share of records, then insights may mostly reflect that country's buying pattern rather
than global behavior. This matters when making business decisions across regions.
""")

    print("\nQ3_v: Is the City dataset concentrated in a few cities or spread out?")
    print("-" * 75)
    print(city_comment)
    print("""
Q3_v Explanation:
City distribution is checked to see whether orders are concentrated in a few major cities or
spread across many locations. This is important because strong city concentration may affect
logistics, shipping cost, regional planning, and sales strategy.
""")

    print("\nQ3 categorical summary saved at:", summary_path)
    print("Q3 figures saved inside:", FIGURES_DIR)

    return summary_df


if __name__ == "__main__":
    run_q3_univariate_categorical()
