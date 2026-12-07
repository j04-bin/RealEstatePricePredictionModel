"""
Model Training Module for Real Estate Price Classifier
Implements a Soft-Voting Classifier for property price prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def discretize_price(y: pd.Series, bins: int = 5) -> pd.Series:
    """
    Convert continuous price into discrete classes for classification.
    
    Args:
        y: Series of prices.
        bins: Number of price classes.
        
    Returns:
        Series of price class labels.
    """
    return pd.qcut(y, q=bins, labels=False, duplicates="drop")


def build_soft_voting_classifier() -> VotingClassifier:
    """
    Build a Soft-Voting Classifier with multiple base estimators.
    
    Returns:
        Configured VotingClassifier.
    """
    estimators = [
        ("rf", RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=42,
            n_jobs=-1
        )),
        ("gb", GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )),
        ("lr", LogisticRegression(
            max_iter=1000,
            random_state=42,
            multi_class="multinomial"
        ))
    ]
    
    voting_clf = VotingClassifier(
        estimators=estimators,
        voting="soft"
    )
    
    return voting_clf


def train_and_evaluate(X, y, feature_names: list = None):
    """
    Train the Soft-Voting Classifier and evaluate performance.
    
    Args:
        X: Feature matrix.
        y: Target variable (discretized prices).
        feature_names: List of feature names for reporting.
        
    Returns:
        Trained model and evaluation metrics.
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Build and train model
    model = build_soft_voting_classifier()
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n=== Model Evaluation ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    target_names = [f"Class {i}" for i in range(len(np.unique(y)))]
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Feature importance (average across estimators)
    if hasattr(model, "estimators_"):
        importances = np.mean([
            est.feature_importances_ for est in model.estimators_
        ], axis=0)
        
        if feature_names:
            feat_imp = pd.DataFrame({
                "feature": feature_names,
                "importance": importances
            }).sort_values(by="importance", ascending=False)
            
            print(f"\nTop 10 Important Features:")
            print(feat_imp.head(10))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            sns.barplot(x="importance", y="feature", data=feat_imp.head(10))
            plt.title("Top 10 Feature Importances")
            plt.tight_layout()
            plt.savefig("reports/feature_importance.png", dpi=150)
            print("Feature importance plot saved to reports/feature_importance.png")
    
    # Confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)
    print("Confusion matrix saved to reports/confusion_matrix.png")
    
    return model, accuracy


if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("data/processed_data.csv")
    
    # Import feature engineering
    import sys
    sys.path.insert(0, "src")
    from feature_engineering import engineer_features, prepare_features
    
    # Engineer features
    df_featured = engineer_features(df)
    X, y, feature_names, scaler = prepare_features(df_featured, target_col="price")
    
    # Discretize target for classification
    y_classes = discretize_price(df["price"], bins=5)
    
    # Train and evaluate
    model, accuracy = train_and_evaluate(X, y_classes, feature_names)
