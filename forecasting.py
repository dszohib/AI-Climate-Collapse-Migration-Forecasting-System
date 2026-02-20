import os
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def forecast_migration(input_file="outputs/climate_predictions.csv"):
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv(input_file)

    df_grouped = df.groupby("year")["predicted_migration_population"].sum().reset_index()

    df_grouped = df_grouped.sort_values("year")
    series = df_grouped["predicted_migration_population"]

    model = ARIMA(series, order=(2, 1, 2))
    model_fit = model.fit()

    forecast_steps = 10
    forecast = model_fit.forecast(steps=forecast_steps)

    last_year = df_grouped["year"].max()
    forecast_years = list(range(last_year + 1, last_year + 1 + forecast_steps))

    forecast_df = pd.DataFrame({
        "year": forecast_years,
        "forecasted_migration_population": forecast.astype(int)
    })

    forecast_df.to_csv("outputs/migration_forecast.csv", index=False)

    print("✅ Migration forecast saved to outputs/migration_forecast.csv")

if __name__ == "__main__":
    forecast_migration()
