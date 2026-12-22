"""Step 2: day-ahead price forecasts (Naive-1, Naive-7, LightGBM) for horizons 1..7 days.

Timing: the forecast is issued on day D at 10:00 local time. At that moment the prices
up to the end of day D are known (day-ahead auction of D-1), generation only up to the
end of day D-1. All features below use only this information (no leakage).

To stay correct around clock changes we work with a table "one row per local day,
one column per local hour 0..23" instead of shifting UTC timestamps.

Run alone (needs data/processed/hourly.csv):  python -m src.forecast
"""
import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import FORECAST_FILE, HORIZONS, LGBM_GRID, SEED, TABLES_DIR, TIMEZONE
from src.data import assign_split, load_hourly, local_dates

FEATURES = ["hour", "weekday", "month", "holiday",
            "price_d", "price_d1", "mean_d", "wind_d1", "solar_d1"]
MODELS = ["naive1", "naive7", "lightgbm"]


def day_hour_table(series, days):
    """Hourly UTC series -> table with one row per local day and columns 0..23 (local hour).

    The October day has two 02:00 values: they are averaged.
    The March day has no 02:00: it is filled with 01:00 (only used as a feature).
    """
    local = series.index.tz_convert(TIMEZONE)
    frame = pd.DataFrame({"day": local_dates(series.index), "hour": local.hour,
                          "value": series.to_numpy()})
    table = frame.pivot_table(index="day", columns="hour", values="value", aggfunc="mean")
    table = table.reindex(index=days, columns=range(24))
    return table.ffill(axis=1, limit=1)


def to_long(table):
    """Table (day x hour) -> Series indexed by (day, hour)."""
    index = pd.MultiIndex.from_product([table.index, table.columns], names=["issue_date", "hour"])
    return pd.Series(table.to_numpy().ravel(), index=index)


def build_dataset(hourly, h):
    """One row per (issue day D, hour) with target D+h, the naive forecasts and the features."""
    dates = local_dates(hourly.index)
    days = pd.date_range(dates.min(), dates.max(), freq="D")   # consecutive days -> shift(n) = n days
    price = day_hour_table(hourly["price"], days)
    wind = day_hour_table(hourly["wind_onshore"] + hourly["wind_offshore"], days)
    solar = day_hour_table(hourly["solar"], days)
    daily_mean = pd.DataFrame({hour: price.mean(axis=1) for hour in range(24)})

    data = pd.DataFrame({
        "actual": to_long(price.shift(-h)),       # price of the target day D+h
        "naive1": to_long(price),                 # same hour on day D
        "naive7": to_long(price.shift(7 - h)),    # same hour on day D+h-7 (one week before target)
        "price_d": to_long(price),                # same hour on D
        "price_d1": to_long(price.shift(1)),      # same hour on D-1
        "mean_d": to_long(daily_mean),            # mean price of D
        "wind_d1": to_long(wind.shift(1)),        # wind generation, same hour on D-1
        "solar_d1": to_long(solar.shift(1)),      # solar generation, same hour on D-1
    }).reset_index()

    data["horizon"] = h
    data["target_date"] = data["issue_date"] + pd.Timedelta(days=h)
    data["weekday"] = data["target_date"].dt.day_of_week
    data["month"] = data["target_date"].dt.month
    german_holidays = holidays.Germany(years=range(days.min().year, days.max().year + 2))
    data["holiday"] = data["target_date"].dt.date.map(lambda d: int(d in german_holidays))
    data["split"] = assign_split(data["target_date"])
    return data


def fit_lightgbm(train, params):
    """Train one LightGBM regression model on the feature columns (native LightGBM API)."""
    settings = {"objective": "regression", "num_leaves": params["num_leaves"],
                "learning_rate": params["learning_rate"], "seed": SEED,
                "deterministic": True, "num_threads": 1, "verbose": -1}
    dataset = lgb.Dataset(train[FEATURES], label=train["actual"])
    return lgb.train(settings, dataset, num_boost_round=params["num_rounds"])


def mae(actual, predicted):
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted):
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def forecast_horizon(hourly, h):
    """Tune on validation, retrain on train+validation, return test-period forecasts for one horizon."""
    data = build_dataset(hourly, h)
    known = data["actual"].notna()
    train = data[known & (data["split"] == "train")]
    val = data[known & (data["split"] == "validation")]

    scores = [mae(val["actual"], fit_lightgbm(train, p).predict(val[FEATURES])) for p in LGBM_GRID]
    best = LGBM_GRID[int(np.argmin(scores))]
    print(f"  h={h}: best params {best}, validation MAE {min(scores):.2f}")

    model = fit_lightgbm(pd.concat([train, val]), best)
    test = data[data["split"] == "test"].copy()
    test["lightgbm"] = model.predict(test[FEATURES])
    return test[["issue_date", "horizon", "target_date", "hour", "actual"] + MODELS]


def run_forecasts(hourly):
    """Forecasts for all horizons over the test period, saved to data/processed/forecasts.csv."""
    print("Training LightGBM (one model per horizon) ...")
    forecasts = pd.concat([forecast_horizon(hourly, h) for h in HORIZONS], ignore_index=True)
    forecasts.to_csv(FORECAST_FILE, index=False)
    return forecasts


def load_forecasts():
    """Read data/processed/forecasts.csv back."""
    return pd.read_csv(FORECAST_FILE, parse_dates=["issue_date", "target_date"])


def forecast_errors(forecasts):
    """MAE, RMSE and rMAE (= MAE / MAE of Naive-7) per horizon and model."""
    rows = []
    for h, group in forecasts.groupby("horizon"):
        group = group.dropna(subset=["actual"] + MODELS)   # same hours for every model
        mae_naive7 = mae(group["actual"], group["naive7"])
        for model in MODELS:
            model_mae = mae(group["actual"], group[model])
            rows.append({"horizon": h, "model": model, "MAE": model_mae,
                         "RMSE": rmse(group["actual"], group[model]),
                         "rMAE": model_mae / mae_naive7, "n_hours": len(group)})
    return pd.DataFrame(rows)


def main():
    """Run step 2."""
    forecasts = run_forecasts(load_hourly())
    errors = forecast_errors(forecasts)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    errors.to_csv(TABLES_DIR / "forecast_errors.csv", index=False)
    print("\nTest MAE (EUR/MWh) by horizon:")
    print(errors.pivot(index="horizon", columns="model", values="MAE").round(2))
    return forecasts, errors


if __name__ == "__main__":
    main()
