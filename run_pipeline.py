from generate_dataset import generate_climate_dataset
from train_model import train_models
from predict_risk import predict_risk
from forecasting import forecast_migration
from plot_graphs import plot_graphs
from generate_report import generate_report

def run_pipeline():
    print("\n🚀 STEP 1: Generating Dataset...")
    generate_climate_dataset()

    print("\n🚀 STEP 2: Training Models...")
    train_models()

    print("\n🚀 STEP 3: Predicting Climate Collapse & Migration Risk...")
    predict_risk()

    print("\n🚀 STEP 4: Forecasting Future Migration Waves...")
    forecast_migration()

    print("\n🚀 STEP 5: Plotting Graphs...")
    plot_graphs()

    print("\n🚀 STEP 6: Generating Intelligence Report...")
    generate_report()

    print("\n✅ FULL PIPELINE COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    run_pipeline()
