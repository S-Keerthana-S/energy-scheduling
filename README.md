# AI-Based Energy-Aware Production Scheduling Using Electricity Price Forecasting

A small Python project: forecast German day-ahead electricity prices (LightGBM vs. naive
benchmarks), use the forecast to schedule flexible factory jobs with a MILP, and measure
the cost and CO2 savings against a fixed schedule.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS only:** LightGBM needs OpenMP: `brew install libomp`
(without it you get `Library not loaded: @rpath/libomp.dylib`).

## Run

```bash
python run.py                      # steps 1-6, about 4 minutes
```

The raw data is already in `data/raw/`. To download it again from SMARD (~10 minutes):
`python -m src.download`.

Each step can also be run on its own (it reads the files written by the step before):

```bash
python -m src.data        # step 1 -> data/processed/hourly.csv
python -m src.forecast    # step 2 -> data/processed/forecasts.csv, outputs/tables/forecast_errors.csv
python -m src.co2         # step 3 -> prints CO2 intensity
python -m src.evaluate    # steps 4+5 -> outputs/tables/*.csv
python -m src.plots       # step 6 -> outputs/figures/*.png
```

## Files

| File | What it does |
|---|---|
| `src/config.py` | **All settings**: paths, dates, data split, job data, emission factors, LightGBM grid |
| `src/download.py` | Downloads the raw data from the SMARD API into `data/raw/` (run once) |
| `src/data.py` | Step 1: reads the SMARD CSVs, converts local time to UTC, averages 15-min prices to hourly, drops days with missing prices, adds the train/validation/test split |
| `src/forecast.py` | Step 2: Naive-1, Naive-7 and LightGBM (one model per horizon 1-7 days), tuning on validation, test errors |
| `src/co2.py` | Step 3: hourly CO2 intensity = generation-weighted emission factors |
| `src/schedule.py` | Step 4: weekly jobs, fixed schedule, cost-minimising MILP (PuLP + CBC) |
| `src/evaluate.py` | Step 5: weekly backtest of the three strategies, summary, sensitivity, hypotheses H1-H4 |
| `src/plots.py` | Step 6: figures |
| `run.py` | Runs steps 1-6 in order and prints a final summary |

## Outputs

`outputs/tables/`
- `forecast_errors.csv`: MAE, RMSE, rMAE per horizon and model (test period)
- `weekly_results.csv`: cost (EUR), CO2 (kg) and savings vs fixed per week and strategy
- `summary.csv`: totals per strategy and the capture ratio
- `sensitivity.csv`: the same with job time windows x 0.5 / 1.0 / 1.5
- `hypotheses.csv`: H1-H4, the numbers and supported / not supported

`outputs/figures/`: forecast error by horizon, example week, weekly savings, cost and CO2 by strategy (300 dpi).

## Method in short

- **Data:** SMARD (Bundesnetzagentur), DE-LU day-ahead price, generation by source, total
  consumption, 2023-01-01 to 2026-09-30. Train 2023-2025, validation 2026-Q1, test 2026-04 to 2026-09.
- **Forecast timing:** issued on day D at 10:00 for days D+1 ... D+7. Prices are known up to the
  end of D, generation up to the end of D-1. Features: hour, weekday, month, German public holiday,
  price same hour on D and D-1, mean price of D, wind and solar same hour on D-1.
- **Strategies (same jobs, all evaluated with actual prices):** fixed (start at 08:00, forklift 22:00),
  forecast-based MILP (forecast issued Sunday 10:00), perfect-knowledge MILP (actual prices).
- **Capture ratio** = saving of forecast-based / saving of perfect knowledge.

## Modelling choices worth knowing

- A planning week is 168 consecutive hours starting Monday 00:00 local time.
- Job windows that would end after the week are cut at the end of the week. So the Sunday
  forklift charge (18:00-06:00) must finish by Sunday 24:00, and its fixed start moves from
  22:00 to 20:00.
- The compressed-air duration (1 or 2 h) is random but seeded by week number (seed 42), so all
  strategies and window scales get identical jobs.
- Around clock changes the forecast works on local (day, hour) values: the two 02:00 hours in
  October are averaged, and the missing 02:00 in March is filled from 01:00 (features only).
- The nuclear column is dropped on purpose (last German plants closed on 15.04.2023).
- Pumped storage is excluded from the CO2 mix (storage, not generation).
- Fixed random seed 42 everywhere. LightGBM runs single-threaded and deterministic.

## Data source

Bundesnetzagentur | SMARD.de, licence CC BY 4.0.
