"""Train a Linear Regression model on the California Housing dataset."""
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

def load_data():
    """Fetch the real California Housing dataset from scikit-learn."""
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()
    return df, list(dataset.feature_names), dataset.target_names[0]

def main():
    df, feature_names, target_name = load_data()

    # Basic data checks and cleaning
    df = df.drop_duplicates()
    df = df.dropna(subset=feature_names + [target_name])

    X = df[feature_names]
    y = df[target_name]  # Target is measured in units of $100,000.

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression())
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "model": "Linear Regression",
        "dataset": "California Housing (scikit-learn)",
        "rows_used": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "mae_in_100k_usd": float(mean_absolute_error(y_test, predictions)),
        "rmse_in_100k_usd": float(mse ** 0.5),
        "r2_score": float(r2_score(y_test, predictions)),
        "target_unit": "100,000 USD"
    }

    joblib.dump(
        {"model": model, "feature_names": feature_names, "target_name": target_name},
        ARTIFACTS / "house_price_model.joblib"
    )
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("Training completed successfully.")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to: {ARTIFACTS / 'house_price_model.joblib'}")

if __name__ == "__main__":
    main()
