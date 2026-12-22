"""Step 6: figures (PNG, 300 dpi) from the result tables.

Run alone (needs the outputs of steps 1-5):  python -m src.plots
"""
import matplotlib
matplotlib.use("Agg")   # write files only, no window
import matplotlib.pyplot as plt
import pandas as pd

from src.co2 import co2_intensity
from src.config import COLORS, DPI, FIGURES_DIR, STRATEGIES, TABLES_DIR
from src.data import load_hourly
from src.evaluate import test_mondays, week_inputs
from src.forecast import load_forecasts
from src.schedule import make_jobs, make_schedules

LABELS = {"fixed": "Fixed", "forecast": "Forecast-based", "perfect": "Perfect knowledge",
          "naive1": "Naive-1", "naive7": "Naive-7", "lightgbm": "LightGBM"}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def save(fig, name):
    """Save a figure to outputs/figures and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=DPI)
    plt.close(fig)
    print("  saved", FIGURES_DIR / name)


def plot_forecast_errors(errors):
    """Line chart: test MAE by horizon for Naive-1, Naive-7 and LightGBM."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, group in errors.groupby("model"):
        ax.plot(group["horizon"], group["MAE"], marker="o", linewidth=2,
                color=COLORS[model], label=LABELS[model])
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_title("Price forecast error by horizon (test period)")
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "forecast_error_by_horizon.png")


def plot_example_week(hourly, forecasts, intensity):
    """Actual prices of the first complete test week with the job blocks of each strategy."""
    for week_number, monday in enumerate(test_mondays()):
        week = week_inputs(monday, hourly, forecasts, intensity)
        if week is not None:
            break
    jobs = make_jobs(week_number)
    schedules = make_schedules(jobs, week["actual"].to_numpy(), week["forecast"].to_numpy())
    machines = sorted({job["machine"] for job in jobs})

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1, 1]})
    axes[0].plot(range(len(week)), week["actual"], color="#191919", linewidth=1.5, label="Actual")
    axes[0].plot(range(len(week)), week["forecast"], color="#666666", linewidth=1,
                 linestyle="--", label="Forecast (issued Sunday 10:00)")
    axes[0].set_ylabel("Price (EUR/MWh)")
    axes[0].set_title(f"Example week starting Monday {monday.date()}")
    axes[0].legend(loc="upper left", ncol=2)

    for ax, strategy in zip(axes[1:], STRATEGIES):
        for job, start in zip(jobs, schedules[strategy]):
            ax.broken_barh([(start, job["duration"])], (machines.index(job["machine"]) - 0.4, 0.8),
                           color=COLORS[strategy], edgecolor="white", linewidth=0.5)
        ax.set_yticks(range(len(machines)), [m.replace("_", " ") for m in machines])
        ax.set_title(LABELS[strategy], loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xticks(range(0, 169, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    axes[-1].set_xlabel("Hour of the week (local time)")
    save(fig, "example_week.png")


def plot_weekly_savings(weekly):
    """Grouped bars: weekly saving vs fixed of forecast-based and perfect knowledge."""
    pivot = weekly.pivot(index="week_start", columns="strategy", values="saving_eur")
    positions = range(len(pivot))
    fig, ax = plt.subplots(figsize=(10, 4))
    for offset, strategy in [(-0.2, "forecast"), (0.2, "perfect")]:
        ax.bar([p + offset for p in positions], pivot[strategy], width=0.4,
               color=COLORS[strategy], label=LABELS[strategy])
    ax.axhline(0, color="#191919", linewidth=0.8)
    ax.set_xticks(list(positions), [str(d)[5:] for d in pivot.index], rotation=90)
    ax.set_xlabel("Week starting (month-day, 2026)")
    ax.set_ylabel("Saving vs fixed (EUR)")
    ax.set_title("Weekly energy cost saving compared with the fixed schedule")
    ax.legend()
    save(fig, "weekly_savings.png")


def plot_cost_and_co2(summary):
    """Two bar charts side by side: total cost and total CO2 per strategy."""
    summary = summary.set_index("strategy").reindex(STRATEGIES)
    colors = [COLORS[s] for s in STRATEGIES]
    labels = [LABELS[s].replace(" ", "\n", 1) for s in STRATEGIES]   # two-line labels, no overlap
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, column, title in [(axes[0], "cost_eur", "Total energy cost (EUR)"),
                              (axes[1], "co2_kg", "Total CO2 emissions (kg)")]:
        bars = ax.bar(labels, summary[column], color=colors)
        ax.bar_label(bars, fmt="%.0f", padding=2)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Test period totals by strategy")
    save(fig, "cost_and_co2_by_strategy.png")


def main():
    """Run step 6: create all figures."""
    hourly = load_hourly()
    forecasts = load_forecasts()
    plot_forecast_errors(pd.read_csv(TABLES_DIR / "forecast_errors.csv"))
    plot_example_week(hourly, forecasts, co2_intensity(hourly))
    plot_weekly_savings(pd.read_csv(TABLES_DIR / "weekly_results.csv"))
    plot_cost_and_co2(pd.read_csv(TABLES_DIR / "summary.csv"))


if __name__ == "__main__":
    main()
