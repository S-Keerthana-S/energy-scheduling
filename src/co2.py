"""Step 3: hourly CO2 intensity of German electricity generation (g CO2-eq per kWh).

Intensity = generation-weighted average of the emission factors in config.py.
Pumped storage is excluded: it stores electricity, it does not generate it.

Run alone (needs data/processed/hourly.csv):  python -m src.co2
"""
import pandas as pd

from src.config import EMISSION_FACTORS
from src.data import load_hourly


def co2_intensity(hourly):
    """Return a Series (UTC index) with the hourly CO2 intensity in g CO2-eq/kWh."""
    sources = list(EMISSION_FACTORS)
    generation = hourly[sources]
    factors = pd.Series(EMISSION_FACTORS)
    return (generation * factors).sum(axis=1, min_count=1) / generation.sum(axis=1, min_count=1)


def main():
    """Run step 3: print a short overview of the CO2 intensity."""
    print("Pumped storage is excluded from the generation mix (storage, not generation).")
    hourly = load_hourly()
    intensity = co2_intensity(hourly)
    print("Mean CO2 intensity (g/kWh) per split:")
    print(intensity.groupby(hourly["split"]).mean().round(1).to_string())
    return intensity


if __name__ == "__main__":
    main()
