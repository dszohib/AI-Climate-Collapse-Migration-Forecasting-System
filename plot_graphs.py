import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_graphs():
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv("outputs/climate_predictions.csv")

    yearly = df.groupby("year")[["predicted_collapse_probability", "predicted_migration_risk"]].mean().reset_index()

    plt.figure(figsize=(10, 6))
    plt.plot(yearly["year"], yearly["predicted_collapse_probability"], marker="o")
    plt.title("Climate Collapse Probability Trend (Avg)")
    plt.xlabel("Year")
    plt.ylabel("Collapse Probability")
    plt.grid(True)
    plt.savefig("outputs/collapse_trend.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(yearly["year"], yearly["predicted_migration_risk"], marker="o")
    plt.title("Migration Risk Trend (Avg)")
    plt.xlabel("Year")
    plt.ylabel("Migration Risk")
    plt.grid(True)
    plt.savefig("outputs/migration_risk_trend.png")
    plt.close()

    df_region = df.groupby("region")["predicted_migration_risk"].mean().sort_values(ascending=False)

    plt.figure(figsize=(12, 6))
    df_region.plot(kind="bar")
    plt.title("Average Migration Risk by Region")
    plt.xlabel("Region")
    plt.ylabel("Avg Migration Risk")
    plt.tight_layout()
    plt.savefig("outputs/migration_heatmap.png")
    plt.close()

    print("✅ Graphs saved inside outputs/ folder.")

if __name__ == "__main__":
    plot_graphs()
