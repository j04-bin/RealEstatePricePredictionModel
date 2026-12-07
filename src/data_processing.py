"""
Data Processing Module for Real Estate Price Classifier
Handles loading, cleaning, and preprocessing of housing data.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_data(data_dir: str = "data") -> pd.DataFrame:
    """
    Load all 7 structural data files and merge them into a single DataFrame.
    """
    data_path = Path(data_dir)
    
    # Load each of the 7 source tables
    listings = pd.read_csv(data_path / "listings.csv")
    properties = pd.read_csv(data_path / "properties.csv")
    sales = pd.read_csv(data_path / "sales.csv")
    rentals = pd.read_csv(data_path / "rentals.csv")
    neighborhoods = pd.read_csv(data_path / "neighborhoods.csv")
    amenities = pd.read_csv(data_path / "amenities.csv")
    market_trends = pd.read_csv(data_path / "market_trends.csv")
    
    # Merge all tables on common keys
    df = listings.merge(properties, on="property_id", how="left")
    df = df.merge(sales, on="property_id", how="left")
    df = df.merge(rentals, on="property_id", how="left")
    df = df.merge(neighborhoods, on="neighborhood_id", how="left")
    df = df.merge(amenities, on="property_id", how="left")
    df = df.merge(market_trends, on=["neighborhood_id", "month"], how="left")
    
    print(f"Loaded merged dataset with {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the merged DataFrame by handling missing values and outliers.
    """
    original_rows = df.shape[0]
    
    # Drop rows where price is missing
    df = df.dropna(subset=["price"])
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing numerical values with median imputation
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0 and col != "price":
            df[col].fillna(df[col].median(), inplace=True)
    
    # Handle missing categorical values with mode imputation
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    
    # Remove outliers in price (values beyond 3 standard deviations)
    mean_price = df["price"].mean()
    std_price = df["price"].std()
    df = df[(df["price"] > mean_price - 3 * std_price) & 
            (df["price"] < mean_price + 3 * std_price)]
    
    print(f"Cleaned data: {original_rows} → {df.shape[0]} rows")
    return df


if __name__ == "__main__":
    df = load_data()
    df_clean = clean_data(df)
    df_clean.to_csv("data/processed_data.csv", index=False)
    print("Processed data saved to data/processed_data.csv")
