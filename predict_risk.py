import os
import joblib
import pandas as pd
from feature_engineering import load_and_engineer_features

def predict_risk():
    os.makedirs("outputs", exist_ok=True)

    df = load_and_engineer_features()

    feature_columns = joblib.load("models/feature_columns.pkl")
    scaler = joblib.load("models/scaler.pkl")

    collapse_model = joblib.load("models/collapse_model.pkl")
    migration_risk_model = joblib.load("models/migration_risk_model.pkl")
    population_model = joblib.load("models/migration_population_model.pkl")

    X = df[feature_columns]
    X_scaled = scaler.transform(X)

    df["predicted_collapse_probability"] = collapse_model.predict(X_scaled)
    df["predicted_migration_risk"] = migration_risk_model.predict(X_scaled)
    df["predicted_migration_population"] = population_model.predict(X_scaled)

    df["predicted_collapse_probability"] = df["predicted_collapse_probability"].clip(0, 1)
    df["predicted_migration_risk"] = df["predicted_migration_risk"].clip(0, 1)

    df.to_csv("outputs/climate_predictions.csv", index=False)

    top_regions = df.sort_values("predicted_migration_risk", ascending=False).head(50)
    top_regions.to_csv("outputs/top_migration_risk_regions.csv", index=False)

    print("✅ Predictions saved to outputs/climate_predictions.csv")
    print("✅ Top risk regions saved to outputs/top_migration_risk_regions.csv")

if __name__ == "__main__":
    predict_risk()
