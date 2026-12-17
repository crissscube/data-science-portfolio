"""Reshape the raw BDG2 files into warehouse-ready Parquet tables.

The meter files are wide (one column per building, one row per hour). SQL over
1,500 columns is unusable for an LLM, so each file is melted into a long table:
one row per (building, meter, hour). Missing readings are dropped rather than
stored as NULL: a gap means "no measurement", and keeping 20M empty rows would
only inflate the table the agent has to scan.

Units (Miller et al., 2020, Sci Data 7:368): energy meters are in kWh, water and
irrigation in liters; timestamps are local time at each site.
"""

from __future__ import annotations

import pandas as pd

import config

METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"]
LITER_METERS = {"water", "irrigation"}

# Source column -> warehouse column. Names are rewritten to be self-explanatory,
# because column names are most of what the agent knows about the data.
METADATA_COLUMNS = {
    "building_id": "building_id",
    "site_id": "site_id",
    "primaryspaceusage": "primary_use",
    "sub_primaryspaceusage": "sub_primary_use",
    "sqm": "floor_area_sqm",
    "sqft": "floor_area_sqft",
    "lat": "latitude",
    "lng": "longitude",
    "timezone": "timezone",
    "industry": "industry",
    "subindustry": "subindustry",
    "heatingtype": "heating_type",
    "yearbuilt": "year_built",
    "numberoffloors": "number_of_floors",
    "occupants": "occupants",
    "energystarscore": "energy_star_score",
    "eui": "eui_reported",
    "leed_level": "leed_level",
}

WEATHER_COLUMNS = {
    "timestamp": "ts",
    "site_id": "site_id",
    "airTemperature": "air_temperature_c",
    "dewTemperature": "dew_temperature_c",
    "cloudCoverage": "cloud_coverage_oktas",
    "precipDepth1HR": "precip_depth_1h_mm",
    "seaLvlPressure": "sea_level_pressure_hpa",
    "windDirection": "wind_direction_deg",
    "windSpeed": "wind_speed_ms",
}


def prepare_buildings() -> pd.DataFrame:
    """Keep descriptive metadata; drop per-meter flags the readings already encode."""
    df = pd.read_csv(config.RAW_DIR / "metadata.csv")
    df = df[list(METADATA_COLUMNS)].rename(columns=METADATA_COLUMNS)
    # The source writes missing categories as the literal string "None".
    df = df.replace({"None": pd.NA})
    for col in ["year_built", "number_of_floors", "occupants", "energy_star_score", "eui_reported"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def prepare_weather() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_DIR / "weather.csv", usecols=list(WEATHER_COLUMNS))
    df = df.rename(columns=WEATHER_COLUMNS)
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def prepare_meter(meter: str) -> pd.DataFrame:
    """Melt one wide meter file into (building_id, meter, ts, reading, unit)."""
    wide = pd.read_csv(config.RAW_DIR / f"{meter}_cleaned.csv", parse_dates=["timestamp"])
    long = wide.melt(id_vars="timestamp", var_name="building_id", value_name="reading")
    long = long.dropna(subset=["reading"]).rename(columns={"timestamp": "ts"})
    long["meter"] = meter
    long["unit"] = "liters" if meter in LITER_METERS else "kWh"
    return long[["building_id", "meter", "ts", "reading", "unit"]]


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    buildings = prepare_buildings()
    buildings.to_parquet(config.PROCESSED_DIR / "buildings.parquet", index=False)
    print(f"buildings        {len(buildings):>12,} rows")

    weather = prepare_weather()
    weather.to_parquet(config.PROCESSED_DIR / "weather.parquet", index=False)
    print(f"weather          {len(weather):>12,} rows")

    meter_dir = config.PROCESSED_DIR / "meter_readings"
    meter_dir.mkdir(exist_ok=True)
    total = 0
    for meter in METERS:
        df = prepare_meter(meter)
        # Every building in the readings must exist in the buildings table,
        # otherwise joins in the agent's SQL would silently drop rows.
        orphans = set(df["building_id"]) - set(buildings["building_id"])
        if orphans:
            raise ValueError(f"{meter}: {len(orphans)} building_ids missing from metadata")
        df.to_parquet(meter_dir / f"{meter}.parquet", index=False)
        total += len(df)
        print(f"{meter:<16} {len(df):>12,} rows  ({df['building_id'].nunique():,} buildings)", flush=True)
    print(f"meter_readings   {total:>12,} rows total")


if __name__ == "__main__":
    main()
