"""Download the raw data from SMARD's public chart API into data/raw/ (run once, ~10 minutes).

The files are written in the German SMARD export format, exactly what src/data.py reads.
Not called by run.py.   Run:  python -m src.download
"""
import json
import time
import urllib.request

import pandas as pd

from src.config import (COLUMN_NAMES, CONSUMPTION_FILE, DOWNLOAD_END, DOWNLOAD_START,
                        GENERATION_FILE, PRICE_FILE, QUARTER_HOUR_PRICES_FROM, RAW_DIR,
                        SMARD_API, SMARD_CONSUMPTION, SMARD_GENERATION, SMARD_PRICE, TIMEZONE)

GERMAN_NAMES = {english: german for german, english in COLUMN_NAMES.items()}
START = pd.Timestamp(DOWNLOAD_START, tz=TIMEZONE).tz_convert("UTC")
END = pd.Timestamp(DOWNLOAD_END, tz=TIMEZONE).tz_convert("UTC") + pd.Timedelta(days=1)


def get_json(url):
    """Download one URL and parse it as JSON."""
    request = urllib.request.Request(url, headers={"User-Agent": "energy-scheduling"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def fetch_series(filter_id, region, resolution):
    """One SMARD series ('hour' or 'quarterhour') between START and END, UTC index.

    SMARD stores every series in weekly chunks: first get the list of chunk start
    times, then download the chunks that overlap our period.
    """
    base = f"{SMARD_API}/{filter_id}/{region}"
    chunks = get_json(f"{base}/index_{resolution}.json")["timestamps"]
    week_ms = 7 * 24 * 3600 * 1000
    first, last = START.value // 10**6 - week_ms, END.value // 10**6
    values = []
    for chunk in chunks:
        if first <= chunk <= last:
            values += get_json(f"{base}/{filter_id}_{region}_{resolution}_{chunk}.json")["series"]
            time.sleep(0.1)   # be polite to the server
    series = pd.Series({pd.Timestamp(t, unit="ms", tz="UTC"): v for t, v in values}, dtype=float)
    return series[(series.index >= START) & (series.index < END)].sort_index()


def german_number(value):
    """1234.5 -> '1.234,50'; missing -> '-'."""
    if pd.isna(value):
        return "-"
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def write_smard_csv(df, step, file_name, unit):
    """Write df (UTC index) like a German SMARD export with local 'Datum von' / 'Datum bis'."""
    local_format = "%d.%m.%Y %H:%M"
    out = pd.DataFrame({
        "Datum von": df.index.tz_convert(TIMEZONE).strftime(local_format),
        "Datum bis": (df.index + step).tz_convert(TIMEZONE).strftime(local_format),
    })
    for column in df.columns:
        out[f"{GERMAN_NAMES[column]} [{unit}] Originalauflösungen"] = df[column].map(german_number).to_numpy()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RAW_DIR / file_name, sep=";", index=False, encoding="utf-8-sig")
    print(f"  saved {RAW_DIR / file_name} ({len(out)} rows)")


def main():
    """Download prices, generation and consumption."""
    print("Downloading prices ...")
    switch = pd.Timestamp(QUARTER_HOUR_PRICES_FROM, tz=TIMEZONE).tz_convert("UTC")
    hourly_prices = fetch_series(*SMARD_PRICE, "hour")
    quarter_prices = fetch_series(*SMARD_PRICE, "quarterhour")
    price = pd.concat([hourly_prices[hourly_prices.index < switch],
                       quarter_prices[quarter_prices.index >= switch]]).to_frame("price")
    step = pd.to_timedelta(["15min" if t >= switch else "1h" for t in price.index])
    write_smard_csv(price, step, PRICE_FILE, "€/MWh")

    print("Downloading generation (12 sources) ...")
    generation = pd.DataFrame({name: fetch_series(fid, "DE", "hour")
                               for name, fid in SMARD_GENERATION.items()})
    write_smard_csv(generation, pd.Timedelta("1h"), GENERATION_FILE, "MWh")

    print("Downloading consumption ...")
    consumption = fetch_series(*SMARD_CONSUMPTION, "hour").to_frame("consumption")
    write_smard_csv(consumption, pd.Timedelta("1h"), CONSUMPTION_FILE, "MWh")


if __name__ == "__main__":
    main()
