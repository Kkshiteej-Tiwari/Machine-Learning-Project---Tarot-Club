"""Central configuration: paths, task definition, split dates, constants.

Every script imports from here so that the task definition (issue time, target
window, coverage rule, split boundaries, thresholds) lives in exactly one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_CPCB = RAW / "cpcb_kaggle"
RAW_WX = RAW / "openmeteo_era5"
PROCESSED = DATA / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = ROOT / "models"

for _p in (RAW_CPCB, RAW_WX, PROCESSED, FIG, TAB, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
TIMEZONE = "Asia/Kolkata"  # CPCB timestamps are local (IST, UTC+05:30); weather is requested in IST too.

# ---------------------------------------------------------------------------
# Forecasting task (see README "Task definition")
# ---------------------------------------------------------------------------
# Forecast issued at 00:00 IST on target day D+1, using only hourly records
# stamped <= 23:00 IST on day D (the hour 23:00-24:00 has closed by issue time).
# Target = arithmetic mean of the hourly PM2.5 values stamped 00:00..23:00 IST of D+1.
TARGET_MIN_HOURS = 18          # >= 18 of 24 valid hours (75 % completeness) for a valid target
FEATURE_DAY_MIN_HOURS = 12     # a past day's daily mean is used as a feature if >= 12 valid hours
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
              "Benzene", "Toluene", "Xylene"]
TARGET_POLLUTANT = "PM2.5"

# High-pollution event: next-day 24-h mean PM2.5 > 90 ug/m3.
# 90 ug/m3 is the lower bound of the PM2.5 sub-index "Poor" band (91-120) of the
# Indian National AQI, which is defined on 24-hour average concentrations, i.e. the
# same averaging period as our target. NOTE: this is a PM2.5-only category, NOT the
# official AQI category (official AQI is the max over several pollutant sub-indices).
HIGH_POLLUTION_THRESHOLD = 90.0
# Indian NAAQS 24-h standard for PM2.5 (used for context in the EDA only).
NAAQS_24H_PM25 = 60.0
# PM2.5 sub-index breakpoints (24-h mean, ug/m3) of the Indian National AQI.
PM25_BANDS = [(0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"),
              (90, 120, "Poor"), (120, 250, "Very Poor"), (250, 1e9, "Severe")]

# Chronological splits on the TARGET date. Each target window (one calendar day)
# lies wholly inside its split, so no target straddles a boundary.
TRAIN_END = "2018-09-30"     # train: first available date .. 2018-09-30
VAL_END = "2019-06-30"       # validation: 2018-10-01 .. 2019-06-30 (contains winter 2018-19)
TEST_END = "2020-07-01"      # test: 2019-07-01 .. 2020-07-01 (full year incl. winter 2019-20)

# Approximate city-centre coordinates (WGS84) used to pick the nearest ERA5
# grid cell. The Kaggle CPCB files give station->city but not station coordinates,
# so meteorology is matched at city level (ERA5 grid is ~0.25 deg ~ 28 km).
CITY_COORDS = {
    "Ahmedabad": (23.0225, 72.5714), "Aizawl": (23.7271, 92.7176),
    "Amaravati": (16.5150, 80.5160), "Amritsar": (31.6340, 74.8723),
    "Bengaluru": (12.9716, 77.5946), "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8160, 83.9190), "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2707), "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.6139, 77.2090), "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266), "Guwahati": (26.1445, 91.7362),
    "Hyderabad": (17.3850, 78.4867), "Jaipur": (26.9124, 75.7873),
    "Jorapokhar": (23.7070, 86.4110), "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639), "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777), "Patna": (25.5941, 85.1376),
    "Shillong": (25.5788, 91.8933), "Talcher": (20.9500, 85.2330),
    "Thiruvananthapuram": (8.5241, 76.9366), "Visakhapatnam": (17.6868, 83.2185),
}

WX_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
           "precipitation", "wind_speed_10m", "wind_direction_10m", "cloud_cover",
           "shortwave_radiation", "boundary_layer_height"]

# Diwali dates (firecracker-related spikes), from the Hindu lunar calendar.
DIWALI = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14"]
