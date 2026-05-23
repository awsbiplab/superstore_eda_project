"""
Q2: Perform Univariate Analysis across all numerical features.

This script answers:
Q2_i   : Which numerical features seem useless in the analysis? Explain why?
Q2_ii  : Which features are uniformly distributed or normally distributed?
Q2_iii : Which features are right-skewed/left-skewed? What does this signify?
Q2_iv  : Which features have a high number of outliers, and discuss the impact.

The script:
1. Loads cleaned.csv from data/processed/
2. Selects all numerical features
3. Creates histogram + KDE plots and boxplots
4. Saves figures with Q2 sub-question prefixes
5. Saves q2_numerical_summary.csv inside outputs/tables/
6. Prints detailed write-up/explanation for each Q2 section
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


def classify_distribution(skewness):
    """Classify feature distribution using skewness."""
    if skewness > 1:
        return "Highly right-skewed"
    elif skewness > 0.5:
        return "Moderately right-skewed"
    elif skewness < -1:
        return "Highly left-skewed"
    elif skewness < -0.5:
        return "Moderately left-skewed"
    else:
        return "Approximately symmetric / close to normal"


def run_q2_univariate_numerical():
    print("\nQ2: Perform Univariate Analysis across all numerical features")
    print("=" * 70)

    df = pd.read_csv(CLEANED_FILE)
    numerical_cols = df.select_dtypes(include="number").columns.tolist()

    print("\nNumerical features found:")
    print(numerical_cols)

    summary_rows = []

    for col in numerical_cols:
        series = df[col].dropna()

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = series[(series < lower_bound) | (series > upper_bound)]

        skewness = series.skew()
        unique_values = series.nunique()
        outlier_percentage = round((len(outliers) / len(series)) * 100, 2)

        summary_rows.append({
            "feature": col,
            "mean": round(series.mean(), 4),
            "median": round(series.median(), 4),
            "std": round(series.std(), 4),
            "min": series.min(),
            "max": series.max(),
            "skewness": round(skewness, 4),
            "distribution_type": classify_distribution(skewness),
            "outlier_count": len(outliers),
            "outlier_percentage": outlier_percentage,
            "unique_values": unique_values
        })

        # Q2_ii and Q2_iii plot: distribution plot
        plt.figure(figsize=(9, 5))
        sns.histplot(series, kde=True)
        plt.title(f"Q2_ii_Q2_iii Distribution Analysis of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"Q2_ii_Q2_iii_{col}_distribution.png", dpi=300)
        plt.close()

        # Q2_iv plot: outlier boxplot
        plt.figure(figsize=(9, 5))
        sns.boxplot(x=series)
        plt.title(f"Q2_iv Outlier Analysis of {col}")
        plt.xlabel(col)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"Q2_iv_{col}_boxplot.png", dpi=300)
        plt.close()

    summary_df = pd.DataFrame(summary_rows)
    summary_path = TABLES_DIR / "q2_numerical_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Q2_i: Useless features
    useless_features = []
    for _, row in summary_df.iterrows():
        feature = row["feature"].lower()
        if row["unique_values"] <= 1 or "id" in feature or feature in ["row_id", "year", "weeknum"]:
            useless_features.append(row["feature"])

    # Q2_ii: Normal/symmetric and uniform-like
    normal_like = summary_df[
        summary_df["distribution_type"] == "Approximately symmetric / close to normal"
    ]["feature"].tolist()

    uniform_like = [
        col for col in numerical_cols
        if "row_id" == col.lower() or "id" in col.lower()
    ]

    # Q2_iii: Skewed features
    right_skewed = summary_df[summary_df["skewness"] > 0.5]["feature"].tolist()
    left_skewed = summary_df[summary_df["skewness"] < -0.5]["feature"].tolist()

    # Q2_iv: High outlier features
    high_outliers = summary_df[summary_df["outlier_percentage"] >= 5]["feature"].tolist()

    print("\nQ2_i: Which features seem useless in the analysis? Explain why?")
    print("-" * 70)
    print("Useless or less useful numerical features:", useless_features)
    print("""
Q2_i Explanation:
Features such as row identifiers, record-count columns, or columns with only one unique value
are not useful for business insight because they do not explain customer behavior, sales,
profit, discount, or shipping performance. Time columns such as year and weeknum may be
useful for trend analysis, but they are less meaningful as pure numerical distribution features.
This step is important because removing or separating weak numerical variables helps keep
the EDA focused on meaningful business measures.
""")

    print("\nQ2_ii: Which features are uniformly distributed or normally distributed?")
    print("-" * 70)
    print("Approximately normal/symmetric features:", normal_like)
    print("Uniform-like features:", uniform_like)
    print("""
Q2_ii Explanation:
A normal-like distribution means values are fairly balanced around the center. A uniform-like
distribution means values are spread almost evenly. In business transaction data, most
important measures such as sales, profit, discount, quantity, and shipping cost are usually
not normally distributed because many orders are small and only a few are very large.
This step is important because distribution shape helps decide whether mean or median is
more reliable for interpretation.
""")

    print("\nQ2_iii: Which features are right-skewed/left-skewed? What does this signify?")
    print("-" * 70)
    print("Right-skewed features:", right_skewed)
    print("Left-skewed features:", left_skewed)
    print("""
Q2_iii Explanation:
Right-skewed features have many smaller values and a few very large values. This usually
means most orders are small, but some orders have very high sales, profit, quantity,
discount, or shipping cost. Left-skewed features have more values concentrated toward the
higher side with fewer small values. Skewness is important because highly skewed features
can make averages misleading, so median and percentile-based analysis become more useful.
""")

    print("\nQ2_iv: Which features have a high number of outliers, and discuss the impact.")
    print("-" * 70)
    print("Features with high outlier percentage:", high_outliers)
    print("""
Q2_iv Explanation:
Outliers were detected using the IQR method. Features with many outliers can strongly
influence averages, correlations, and visualizations. For example, very large sales orders
can increase average sales, and extreme profit/loss values can hide the typical profit
pattern. This step is important because outliers may represent special business cases,
data errors, bulk orders, or high-risk loss-making transactions.
""")

    print("\nQ2 numerical summary saved at:", summary_path)
    print("Q2 figures saved inside:", FIGURES_DIR)

    return summary_df


if __name__ == "__main__":
    run_q2_univariate_numerical()
