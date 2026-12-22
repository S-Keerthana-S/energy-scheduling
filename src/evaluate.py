"""Step 5: weekly backtest of the three strategies, summary, sensitivity and hypotheses.

Run alone (needs hourly.csv, forecasts.csv and forecast_errors.csv):  python -m src.evaluate
"""
import pandas as pd

from src.co2 import co2_intensity
from src.config import HOURS_PER_WEEK, SPLITS, STRATEGIES, TABLES_DIR, TIMEZONE, WINDOW_SCALES
from src.data import load_hourly, local_dates
from src.forecast import load_forecasts
from src.schedule import make_jobs, make_schedules, schedule_total


def test_mondays():
    """Mondays of all full weeks (Monday..Sunday) inside the test period."""
    start, end = pd.Timestamp(SPLITS["test"][0]), pd.Timestamp(SPLITS["test"][1])
    mondays = pd.date_range(start, end, freq="W-MON")
    return [m for m in mondays if m + pd.Timedelta(days=6) <= end]


def week_inputs(monday, hourly, forecasts, intensity):
    """Actual prices, forecast prices (issued Sunday 10:00) and CO2 intensity for 168 slots.

    Returns None (and prints why) if any value of the week is missing.
    """
    start = pd.Timestamp(monday, tz=TIMEZONE).tz_convert("UTC")
    slots = pd.date_range(start, periods=HOURS_PER_WEEK, freq="1h")

    issued = forecasts[forecasts["issue_date"] == monday - pd.Timedelta(days=1)]
    by_day_hour = issued.set_index(["target_date", "hour"])["lightgbm"]
    keys = pd.MultiIndex.from_arrays([local_dates(slots), slots.tz_convert(TIMEZONE).hour])

    week = pd.DataFrame({"actual": hourly["price"].reindex(slots).to_numpy(),
                         "forecast": by_day_hour.reindex(keys).to_numpy(),
                         "co2": intensity.reindex(slots).to_numpy()}, index=slots)
    if week.isna().any().any():
        print(f"  week {monday.date()} skipped (missing: {week.columns[week.isna().any()].tolist()})")
        return None
    return week


def backtest(hourly, forecasts, intensity, window_scale=1.0):
    """Cost (EUR), CO2 (kg) and savings vs fixed for every test week and strategy."""
    rows = []
    for week_number, monday in enumerate(test_mondays()):
        week = week_inputs(monday, hourly, forecasts, intensity)
        if week is None:
            continue
        jobs = make_jobs(week_number, window_scale)
        actual = week["actual"].to_numpy()
        schedules = make_schedules(jobs, actual, week["forecast"].to_numpy())
        for strategy, starts in schedules.items():   # always evaluated with ACTUAL prices
            rows.append({"week_start": monday.date(), "strategy": strategy,
                         "cost_eur": schedule_total(jobs, starts, actual),
                         "co2_kg": schedule_total(jobs, starts, week["co2"].to_numpy())})
    weekly = pd.DataFrame(rows)
    fixed = weekly[weekly["strategy"] == "fixed"].set_index("week_start")
    weekly["saving_eur"] = weekly["week_start"].map(fixed["cost_eur"]) - weekly["cost_eur"]
    weekly["co2_saving_kg"] = weekly["week_start"].map(fixed["co2_kg"]) - weekly["co2_kg"]
    return weekly


def capture_ratio(weekly):
    """Total saving of forecast-based / total saving of perfect knowledge."""
    saving = weekly.groupby("strategy")["saving_eur"].sum()
    return saving["forecast"] / saving["perfect"]


def summarise(weekly):
    """Totals over all weeks per strategy, savings in EUR and % vs fixed, capture ratio."""
    total = weekly.groupby("strategy")[["cost_eur", "co2_kg", "saving_eur", "co2_saving_kg"]].sum()
    total = total.reindex(STRATEGIES)
    total["saving_pct"] = 100 * total["saving_eur"] / total.loc["fixed", "cost_eur"]
    total["co2_saving_pct"] = 100 * total["co2_saving_kg"] / total.loc["fixed", "co2_kg"]
    total["capture_ratio"] = capture_ratio(weekly)
    total["n_weeks"] = weekly["week_start"].nunique()
    return total.reset_index()


def hypotheses(errors, summary):
    """Check H1-H4 and return a table with the numbers and the result."""
    mae = errors.pivot(index="horizon", columns="model", values="MAE")
    rmae = errors[errors["model"] == "lightgbm"].set_index("horizon")["rMAE"]
    total = summary.set_index("strategy")
    capture = total.loc["forecast", "capture_ratio"]

    h1 = bool(((mae["lightgbm"] < mae["naive1"]) & (mae["lightgbm"] < mae["naive7"])).all())
    rows = [
        ("H1", "LightGBM MAE lower than Naive-1 and Naive-7 for every horizon (rMAE < 1)",
         "rMAE by horizon: " + ", ".join(f"{v:.2f}" for v in rmae), h1),
        ("H2", "Forecast-based cost lower than fixed",
         f"{total.loc['forecast', 'cost_eur']:.0f} vs {total.loc['fixed', 'cost_eur']:.0f} EUR",
         total.loc["forecast", "cost_eur"] < total.loc["fixed", "cost_eur"]),
        ("H3", "Forecast-based CO2 lower than fixed",
         f"{total.loc['forecast', 'co2_kg']:.0f} vs {total.loc['fixed', 'co2_kg']:.0f} kg",
         total.loc["forecast", "co2_kg"] < total.loc["fixed", "co2_kg"]),
        ("H4", "Capture ratio > 50 %", f"{100 * capture:.1f} %", capture > 0.5),
    ]
    table = pd.DataFrame(rows, columns=["hypothesis", "statement", "numbers", "supported"])
    table["result"] = table["supported"].map({True: "supported", False: "not supported"})
    return table.drop(columns="supported")


def main():
    """Run step 5 and save all result tables."""
    hourly = load_hourly()
    forecasts = load_forecasts()
    intensity = co2_intensity(hourly)
    errors = pd.read_csv(TABLES_DIR / "forecast_errors.csv")

    sensitivity, weekly = [], None
    for scale in WINDOW_SCALES:
        print(f"Backtest with window scale {scale} ...")
        result = backtest(hourly, forecasts, intensity, scale)
        sensitivity.append(summarise(result).assign(window_scale=scale))
        if scale == 1.0:
            weekly = result
    sensitivity = pd.concat(sensitivity, ignore_index=True)
    summary = summarise(weekly)
    hypo = hypotheses(errors, summary)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(TABLES_DIR / "weekly_results.csv", index=False)
    summary.to_csv(TABLES_DIR / "summary.csv", index=False)
    sensitivity.to_csv(TABLES_DIR / "sensitivity.csv", index=False)
    hypo.to_csv(TABLES_DIR / "hypotheses.csv", index=False)

    print("\nSummary (window scale 1.0):")
    print(summary.round(2).to_string(index=False))
    print("\nSensitivity:")
    print(sensitivity[["window_scale", "strategy", "cost_eur", "saving_pct", "capture_ratio"]]
          .round(3).to_string(index=False))
    print("\nHypotheses:")
    for _, row in hypo.iterrows():
        print(f"  {row['hypothesis']}: {row['result']:<14} {row['statement']}  ({row['numbers']})")
    return weekly, summary, sensitivity, hypo


if __name__ == "__main__":
    main()
