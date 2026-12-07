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
    """
    df = df.copy()
    
    # Create price per square foot
    if "living_area_sqft" in df.columns:
        df["price_per_sqft"] = df["price"] / df["living_area_sqft"]
    
    # Create price per bedroom
    if "bedrooms" in df.columns:
        df["price_per_bedroom"] = df["price"] / df["bedrooms"]
    
    # Create price per bathroom
    if "bathrooms" in df.columns:
        df["price_per_bathroom"] = df["price"] / df["bathrooms"]
    
    # Create property age
    if "year_built" in df.columns:
        df["property_age"] = 2026 - df["year_built"]
    
    # Create total rooms
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    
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
    """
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
