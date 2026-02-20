import os
import numpy as np
import pandas as pd
import random

def generate_climate_dataset(output_path="data/climate_migration_data.csv", n_rows=3000):
    os.makedirs("data", exist_ok=True)

    regions = [
        "South Asia", "Middle East", "North Africa", "Sub-Saharan Africa",
        "Europe", "North America", "Latin America", "East Asia", "Central Asia"
    ]

    countries = [
        "India", "Pakistan", "Bangladesh", "Afghanistan", "Iran", "Iraq",
        "Saudi Arabia", "Egypt", "Nigeria", "Sudan", "Somalia", "Germany",
        "France", "USA", "Mexico", "Brazil", "China", "Japan", "Indonesia"
    ]

    years = list(range(2000, 2026))

    data = []

    for _ in range(n_rows):
        region = random.choice(regions)
        country = random.choice(countries)
        year = random.choice(years)

        temperature_rise = np.random.uniform(0.5, 4.5)
        sea_level_rise = np.random.uniform(0.1, 1.5)
        drought_index = np.random.uniform(0, 1)
        flood_risk_index = np.random.uniform(0, 1)
        crop_failure_prob = np.random.uniform(0, 1)
        water_scarcity = np.random.uniform(0, 1)

        economic_instability = np.random.uniform(0, 1)
        unemployment_rate = np.random.uniform(2, 30)
        conflict_risk = np.random.uniform(0, 1)

        population_density = np.random.uniform(10, 2000)
        co2_emissions = np.random.uniform(0.1, 20)

        disaster_frequency = np.random.randint(0, 15)

        collapse_score = (
            (temperature_rise / 5) * 0.2 +
            (sea_level_rise / 2) * 0.1 +
            drought_index * 0.15 +
            flood_risk_index * 0.15 +
            crop_failure_prob * 0.15 +
            water_scarcity * 0.15 +
            economic_instability * 0.05 +
            conflict_risk * 0.05
        )

        collapse_probability = min(1.0, max(0.0, collapse_score + np.random.normal(0, 0.05)))

        migration_risk = (
            collapse_probability * 0.4 +
            economic_instability * 0.2 +
            conflict_risk * 0.2 +
            (unemployment_rate / 30) * 0.2
        )

        migration_risk = min(1.0, max(0.0, migration_risk + np.random.normal(0, 0.05)))

        expected_migration_population = int(
            population_density * migration_risk * np.random.uniform(0.05, 0.25)
        )

        data.append({
            "year": year,
            "region": region,
            "country": country,
            "temperature_rise": temperature_rise,
            "sea_level_rise": sea_level_rise,
            "drought_index": drought_index,
            "flood_risk_index": flood_risk_index,
            "crop_failure_prob": crop_failure_prob,
            "water_scarcity": water_scarcity,
            "economic_instability": economic_instability,
            "unemployment_rate": unemployment_rate,
            "conflict_risk": conflict_risk,
            "population_density": population_density,
            "co2_emissions": co2_emissions,
            "disaster_frequency": disaster_frequency,
            "collapse_probability": collapse_probability,
            "migration_risk": migration_risk,
            "expected_migration_population": expected_migration_population
        })

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"✅ Dataset generated and saved at: {output_path}")

if __name__ == "__main__":
    generate_climate_dataset()
