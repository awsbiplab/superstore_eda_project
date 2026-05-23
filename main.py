from src.solutions.q1_data_cleaning import run_q1_data_cleaning
from src.solutions.q2_univariate_numerical import run_q2_univariate_numerical
from src.solutions.q3_perform_univariate_analysis_across_all_categorical_feature import run_q3_univariate_categorical
from src.solutions.q4_perform_bivariant_analysis_for_numerical_to_numerical_features import run_q4_bivariate_numerical
from src.solutions.q5_bi_variant_analysis_for_categorical_to_numerical_features import run_q5_bivariate_categorical_numerical
from src.solutions.q6_Perform_Bivariate_Analysis_for_Market import run_q6_bivariate_market_analysis


def main():
    print("Starting Superstore EDA Project")
    print("=" * 40)

    # cleaned_df = run_q1_data_cleaning()
    #
    # print("=" * 40)
    # print("Cleaned dataset shape:", cleaned_df.shape)
    # print("Q1 Data Cleaning Completed Successfully")
    #
    #
    # run_q2_univariate_numerical()
    # print("Q2  Perform Univariate Analysis across all numerical features, Completed Successfully")
    #
    # run_q3_univariate_categorical()
    # print("Q3  Perform Univariate Analysis across all categorical features, Completed Successfully")

    # run_q4_bivariate_numerical()
    # print("Q4 Perform Bivariant Analysis for numerical-to-numerical features, Completed Successfully")
    # run_q5_bivariate_categorical_numerical()
    # print("Q5 Perform Bi-variant Analysis for categorical to numerical features, Completed Successfully")

    run_q6_bivariate_market_analysis()
    print("Q6 Perform Bi-variant Analysis for categorical to numerical featuresPerform Bivariate Analysis for Market features against Region, Category, and Country , Completed Successfully")


if __name__ == "__main__":
    main()

