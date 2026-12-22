"""Step 1: load the raw SMARD CSV files, clean them and save one hourly file (UTC).

Run alone:  python -m src.data
"""
import pandas as pd

from src.config import (COLUMN_NAMES, CONSUMPTION_FILE, DROP_COLUMNS, GENERATION_FILE,
                        HOURLY_FILE, PRICE_FILE, RAW_DIR, SPLITS, TIMEZONE)


def to_utc(local_times):
    """Convert SMARD local time strings ("31.12.2023 14:00", Europe/Berlin) to UTC.

    October: the hour 02:00 appears twice; the order in the file tells which is which
    ("infer"). March: the hour 02:00 does not exist and is not in the file.
    """
    local = pd.DatetimeIndex(pd.to_datetime(local_times, format="%d.%m.%Y %H:%M"))
    return local.tz_localize(TIMEZONE, ambiguous="infer").tz_convert("UTC")


def read_smard(file_name):
    """Read one SMARD CSV, index it by UTC start time and give the columns English names."""
    df = pd.read_csv(RAW_DIR / file_name, sep=";", decimal=",", thousands=".",
                     na_values="-", encoding="utf-8-sig")
    df.index = to_utc(df["Datum von"])
    df = df.drop(columns=["Datum von", "Datum bis"])
    df.columns = [col.split(" [")[0] for col in df.columns]       # "Biomasse [MWh] ..." -> "Biomasse"
    known = [col for col in df.columns if col in COLUMN_NAMES]   # drops e.g. other price zones
    return df[known].rename(columns=COLUMN_NAMES)


def local_dates(index):
    """Local calendar date (Europe/Berlin) of every UTC timestamp, as normalised Timestamps."""
    return index.tz_convert(TIMEZONE).tz_localize(None).normalize()


def assign_split(dates):
    """Return 'train' / 'validation' / 'test' (or None) for every local date."""
    dates = pd.Series(pd.DatetimeIndex(dates))
    split = pd.Series(None, index=dates.index, dtype=object)
    for name, (start, end) in SPLITS.items():
        split[(dates >= start) & (dates <= end)] = name
    return split.to_numpy()


def full_hour_index():
    """All UTC hours from the first train day 00:00 to the last test day 24:00 (local)."""
    start = pd.Timestamp(SPLITS["train"][0], tz=TIMEZONE)
    end = pd.Timestamp(SPLITS["test"][1], tz=TIMEZONE) + pd.Timedelta(days=1)
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_convert("UTC")


def drop_missing_price_days(df):
    """Remove every local day that has at least one missing price (no interpolation)."""
    dates = local_dates(df.index)
    bad_days = sorted(set(dates[df["price"].isna()]))
    print(f"Days with missing prices (removed): {len(bad_days)}")
    for day in bad_days:
        print("   ", day.date())
    return df[~dates.isin(bad_days)]


def build_hourly():
    """Load all raw files, clean them, save data/processed/hourly.csv and return it."""
    price = read_smard(PRICE_FILE)[["price"]]
    generation = read_smard(GENERATION_FILE)
    consumption = read_smard(CONSUMPTION_FILE)

    # Prices are 15-minute since 01.10.2025: the hourly mean handles both resolutions.
    df = pd.concat([price.resample("1h").mean(),
                    generation.resample("1h").mean(),
                    consumption.resample("1h").mean()], axis=1)
    df = df.reindex(full_hour_index())   # hours missing in the files become NaN

    empty = [col for col in df.columns if df[col].isna().all()]
    removed = empty + [col for col in DROP_COLUMNS if col in df.columns and col not in empty]
    print(f"Dropped columns: {removed}  (empty: {empty}, by config: {DROP_COLUMNS})")
    df = df.drop(columns=removed)

    df = drop_missing_price_days(df)
    df["split"] = assign_split(local_dates(df.index))
    df.index.name = "timestamp_utc"

    HOURLY_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(HOURLY_FILE)
    print_summary(df)
    return df


def load_hourly():
    """Read data/processed/hourly.csv back with a UTC DatetimeIndex."""
    df = pd.read_csv(HOURLY_FILE, index_col="timestamp_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def print_summary(df):
    """Print a short overview of the cleaned data."""
    print(f"\nSaved {HOURLY_FILE}")
    print(f"Rows: {len(df)}  from {df.index.min()} to {df.index.max()} (UTC)")
    print("Rows per split:", df["split"].value_counts().to_dict())
    print("Columns:", [c for c in df.columns if c != "split"])
    missing = df.drop(columns="split").isna().sum()
    print("Missing values left:", missing[missing > 0].to_dict() or "none")
    print(f"Price EUR/MWh: mean {df['price'].mean():.1f}, min {df['price'].min():.1f}, "
          f"max {df['price'].max():.1f}")


def main():
    """Run step 1."""
    build_hourly()


if __name__ == "__main__":
    main()
