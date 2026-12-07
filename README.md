# RealEstatePriceClassifer
This is a comprehensive data science report that moves from data integration and EDA to building a blended machine learning model, optimizing its performance via mathematical programming, and translating results into actionable business strategies for real estate valuation.
Data Integration & Feature Engineering

The analysis integrates raw data from approximately 18,000 U.S. property listings.
Data is sourced from seven complex database tables capturing complementary housing characteristics.
Exploratory Data Analysis (EDA)

Before modeling, the report analyzes the target price distribution and variable interactions.
It identifies key drivers of price variation to understand the structural shape of the variables.
Machine Learning Pipeline

Features are defined by excluding target variables and tracking IDs to prevent data leakage.
The pipeline uses Scikit-Learn for standard normalization and robust imputation.
Three baseline models are constructed: Random Forest, Gradient Boosting, and XGBoost.
Results & Optimization

A Soft-Voting Classifier approach is used, but specifically optimized for regression (implied by RMSE).
Weight optimization is formulated as an SLSQP (Sequential Least Squares Programming) minimization problem.
The goal is to find mixture coefficients that yield the lowest Root-Mean-Squared Error (RMSE) under the constraint that weights sum to 1.
Strategic Recommendations & Limitations

The report provides a strategic action plan and business applications derived from the model’s output.
It acknowledges identified constraints and includes an appendix.
Technical Stack
Language: Python
Libraries: Scikit-Learn (for pipelines, normalization, imputation)
Models: Random Forest, Gradient Boosting, XGBoost
Optimization: SLSQP
Data Volume: ~18,000 listings across 7 source tables

The necessary datasets can be found at this link : https://www.kaggle.com/datasets/tonygordonjr/zillow-real-estate-data/data?select=property_listings.csv 
ALL 7 CSVs MUST BE LOADED FOR SUCCESSFUL IMPLEMENTATION
