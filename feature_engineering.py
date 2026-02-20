import pandas as pd

def load_and_engineer_features(file_path="data/climate_migration_data.csv"):
    df = pd.read_csv(file_path)

    df["temp_x_drought"] = df["temperature_rise"] * df["drought_index"]
    df["flood_x_sea"] = df["flood_risk_index"] * df["sea_level_rise"]
    df["water_crop_interaction"] = df["water_scarcity"] * df["crop_failure_prob"]

    df["risk_pressure_index"] = (
        df["economic_instability"] * 0.3 +
        df["conflict_risk"] * 0.3 +
        (df["unemployment_rate"] / 30) * 0.4
    )

    return df

if __name__ == "__main__":
    df = load_and_engineer_features()
    print(df.head())
