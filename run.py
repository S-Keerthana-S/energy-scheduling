"""Run the whole project in order (steps 1-6) and print a short final summary.

Raw data must be in data/raw/ (download once with:  python -m src.download).
"""
from src import co2, data, evaluate, forecast, plots


def main():
    """Run steps 1-6."""
    print("=== Step 1: data ===")
    data.main()
    print("\n=== Step 2: forecast ===")
    _, errors = forecast.main()
    print("\n=== Step 3: CO2 intensity ===")
    co2.main()
    print("\n=== Steps 4+5: scheduling and evaluation ===")
    _, summary, _, hypotheses = evaluate.main()
    print("\n=== Step 6: figures ===")
    plots.main()

    total = summary.set_index("strategy")
    lgbm = errors[errors["model"] == "lightgbm"]
    print("\n=== Final summary ===")
    print(f"LightGBM mean rMAE over horizons: {lgbm['rMAE'].mean():.2f}")
    for strategy in ["forecast", "perfect"]:
        print(f"{strategy:>8}: saves {total.loc[strategy, 'saving_pct']:.1f} % cost and "
              f"{total.loc[strategy, 'co2_saving_pct']:.1f} % CO2 vs fixed")
    print(f"Capture ratio: {100 * total.loc['forecast', 'capture_ratio']:.1f} %")
    for _, row in hypotheses.iterrows():
        print(f"{row['hypothesis']}: {row['result']}")


if __name__ == "__main__":
    main()
