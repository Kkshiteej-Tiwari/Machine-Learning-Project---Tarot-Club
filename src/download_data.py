"""Data acquisition.

1. CPCB station-level monitoring data, as compiled in the Kaggle dataset
   "Air Quality Data in India (2015 - 2020)" (rohanrao/air-quality-data-in-india,
   version 12, licence CC0 Public Domain; original source https://cpcb.nic.in/).
   Downloaded with `kagglehub` (no credentials needed for this public dataset).
2. Hourly ERA5 reanalysis meteorology for each city (nearest 0.25 deg grid cell
   to the city centre) from the Open-Meteo Historical Weather API
   (https://open-meteo.com/en/docs/historical-weather-api, data CC BY 4.0,
   ERA5 (c) Copernicus Climate Change Service / ECMWF), timestamps in IST.

Usage:  python src/download_data.py
"""
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import requests

import config as C

KAGGLE_REF = "rohanrao/air-quality-data-in-india"
CPCB_FILES = ["station_hour.csv", "station_day.csv", "stations.csv", "city_day.csv", "city_hour.csv"]
WX_URL = "https://archive-api.open-meteo.com/v1/archive"
WX_START, WX_END = "2014-12-01", "2020-07-02"
MAX_RETRIES = 5


def download_cpcb():
    """Copy the CPCB CSV files from the Kaggle dataset into data/raw (skipped if already present)."""
    if all((C.RAW_CPCB / f).exists() for f in CPCB_FILES):
        print("CPCB files already present")
        return
    import kagglehub
    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_REF))
    for file_name in CPCB_FILES:
        src = dataset_dir / file_name
        shutil.copy2(src, C.RAW_CPCB / file_name)
        print("copied", file_name, src.stat().st_size, "bytes")


def download_weather():
    """Fetch hourly ERA5 weather per city from Open-Meteo and record the matched grid cells."""
    grid_info = {}
    for city, (lat, lon) in C.CITY_COORDS.items():
        out = C.RAW_WX / f"{city}.csv"
        if out.exists():
            continue
        params = {"latitude": lat, "longitude": lon, "start_date": WX_START, "end_date": WX_END,
                  "hourly": ",".join(C.WX_VARS), "timezone": C.TIMEZONE, "models": "era5"}
        for attempt in range(MAX_RETRIES):
            response = requests.get(WX_URL, params=params, timeout=120)
            if response.status_code == 200:
                break
            print(city, "HTTP", response.status_code, "retrying")
            time.sleep(20 * (attempt + 1))
        response.raise_for_status()
        payload = response.json()
        df = pd.DataFrame(payload["hourly"])
        df.to_csv(out, index=False)
        grid_info[city] = {"request_lat": lat, "request_lon": lon, "grid_lat": payload["latitude"],
                           "grid_lon": payload["longitude"], "grid_elevation_m": payload.get("elevation"),
                           "rows": len(df), "units": payload["hourly_units"]}
        print(f"{city}: {len(df)} hourly rows, grid cell ({payload['latitude']}, {payload['longitude']})")
        time.sleep(1.5)
    grid_file = C.RAW_WX / "_grid_cells.json"
    existing = json.loads(grid_file.read_text()) if grid_file.exists() else {}
    existing.update(grid_info)
    grid_file.write_text(json.dumps(existing, indent=1))


if __name__ == "__main__":
    download_cpcb()
    download_weather()
