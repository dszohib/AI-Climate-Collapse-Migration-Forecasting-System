import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from feature_engineering import load_and_engineer_features

def train_models():
    os.makedirs("models", exist_ok=True)

    df = load_and_engineer_features()

    target_collapse = df["collapse_probability"]
    target_migration_risk = df["migration_risk"]
    target_population = df["expected_migration_population"]

    drop_cols = ["region", "country", "collapse_probability", "migration_risk", "expected_migration_population"]
    X = df.drop(columns=drop_cols)

    feature_columns = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, target_collapse, test_size=0.2, random_state=42)
    collapse_model = RandomForestRegressor(n_estimators=200, random_state=42)
    collapse_model.fit(X_train, y_train)

    collapse_pred = collapse_model.predict(X_test)
    print("\n📌 Collapse Model Performance:")
    print("MAE:", mean_absolute_error(y_test, collapse_pred))
    print("R2 :", r2_score(y_test, collapse_pred))

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, target_migration_risk, test_size=0.2, random_state=42)
    migration_risk_model = RandomForestRegressor(n_estimators=250, random_state=42)
    migration_risk_model.fit(X_train, y_train)

    risk_pred = migration_risk_model.predict(X_test)
    print("\n📌 Migration Risk Model Performance:")
    print("MAE:", mean_absolute_error(y_test, risk_pred))
    print("R2 :", r2_score(y_test, risk_pred))

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, target_population, test_size=0.2, random_state=42)
    population_model = RandomForestRegressor(n_estimators=300, random_state=42)
    population_model.fit(X_train, y_train)

    pop_pred = population_model.predict(X_test)
    print("\n📌 Migration Population Model Performance:")
    print("MAE:", mean_absolute_error(y_test, pop_pred))
    print("R2 :", r2_score(y_test, pop_pred))

    joblib.dump(collapse_model, "models/collapse_model.pkl")
    joblib.dump(migration_risk_model, "models/migration_risk_model.pkl")
    joblib.dump(population_model, "models/migration_population_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_columns, "models/feature_columns.pkl")

    print("\n✅ Models saved inside models/ folder.")

if __name__ == "__main__":
    train_models()
