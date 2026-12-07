"""
Feature Engineering Module for Real Estate Price Classifier
Creates and transforms features for predictive modeling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features and transform existing ones for modeling.
    
    Args:
        df: Cleaned DataFrame from data_processing.
        
    Returns:
        DataFrame with engineered features.
    """
    df = df.copy()
    
    # Create price per square foot
    df["price_per_sqft"] = df["price"] / df["living_area_sqft"]
    
    # Create price per bedroom
    df["price_per_bedroom"] = df["price"] / df["bedrooms"]
    
    # Create price per bathroom
    df["price_per_bathroom"] = df["price"] / df["bathrooms"]
    
    # Create property age
    if "year_built" in df.columns:
        current_year = 2026
        df["property_age"] = current_year - df["year_built"]
    
    # Create total rooms
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    
    # Create lot size per bedroom
    if "lot_size_sqft" in df.columns:
        df["lot_per_bedroom"] = df["lot_size_sqft"] / df["bedrooms"]
    
    # Encode categorical variables
    categorical_cols = ["property_type", "neighborhood_name", "condition"]
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = df[col].astype(str)
            df[col + "_encoded"] = le.fit_transform(df[col])
            label_encoders[col] = le
    
    # Create interaction features
    if "price_per_sqft" in df.columns and "property_age" in df.columns:
        df["age_adjusted_price"] = df["price_per_sqft"] / (1 + df["property_age"] / 100)
    
    # Create neighborhood price index
    if "neighborhood_name" in df.columns:
        neighborhood_avg = df.groupby("neighborhood_name")["price"].transform("mean")
        df["neighborhood_price_index"] = df["price"] / neighborhood_avg
    
    print(f"Engineered features: {df.shape[1]} columns total")
    return df


def prepare_features(df: pd.DataFrame, target_col: str = "price") -> tuple:
    """
    Separate features and target, then scale numerical features.
    
    Args:
        df: DataFrame with engineered features.
        target_col: Name of the target variable.
        
    Returns:
        Tuple of (X_scaled, y, feature_names, scaler)
    """
    # Drop non-feature columns
    drop_cols = [target_col, "property_id", "neighborhood_name"]
    drop_cols = [col for col in drop_cols if col in df.columns]
    
    X = df.drop(columns=drop_cols)
    y = df[target_col]
    
    # Identify numerical features for scaling
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    
    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    feature_names = X.columns.tolist()
    
    return X, y, feature_names, scaler


if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("data/processed_data.csv")
    df_featured = engineer_features(df)
    X, y, feature_names, scaler = prepare_features(df_featured)
    
    print(f"Features shape: {X.shape}")
    print(f"Feature names: {feature_names}")
