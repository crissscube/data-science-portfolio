"""Create the BDG2 schema in Snowflake and load the prepared Parquet tables.

Table and column COMMENTs are part of the design, not decoration: they are the
semantic layer the agent reads when it inspects the schema, so units, time
zones and caveats are stated where the model will actually see them.
"""

from __future__ import annotations

import pandas as pd
from snowflake.connector.pandas_tools import write_pandas

import config
from warehouse import AGENT_ROLE, connect

DB, SCHEMA, WH = config.SNOWFLAKE_DATABASE, config.SNOWFLAKE_SCHEMA, config.SNOWFLAKE_WAREHOUSE

DDL = [
    f"""CREATE OR REPLACE TABLE BUILDINGS (
        BUILDING_ID       VARCHAR COMMENT 'Unique building id, e.g. Panther_office_Hannah (site_primaryuse_name)',
        SITE_ID           VARCHAR COMMENT 'Campus / site the building belongs to; joins to WEATHER.SITE_ID',
        PRIMARY_USE       VARCHAR COMMENT 'Primary use category, e.g. Education, Office, Lodging/residential',
        SUB_PRIMARY_USE   VARCHAR COMMENT 'More specific use, e.g. Laboratory, Residence Hall',
        FLOOR_AREA_SQM    FLOAT   COMMENT 'Gross floor area in square meters',
        FLOOR_AREA_SQFT   FLOAT   COMMENT 'Gross floor area in square feet',
        LATITUDE          FLOAT   COMMENT 'Site latitude (shared by all buildings of a site)',
        LONGITUDE         FLOAT   COMMENT 'Site longitude (shared by all buildings of a site)',
        TIMEZONE          VARCHAR COMMENT 'Site time zone, e.g. US/Eastern, Europe/London',
        INDUSTRY          VARCHAR COMMENT 'Industry of the building owner; often missing',
        SUBINDUSTRY       VARCHAR COMMENT 'Sub-industry; often missing',
        HEATING_TYPE      VARCHAR COMMENT 'Heating system type; often missing',
        YEAR_BUILT        FLOAT   COMMENT 'Year of construction; often missing',
        NUMBER_OF_FLOORS  FLOAT   COMMENT 'Number of floors; often missing',
        OCCUPANTS         FLOAT   COMMENT 'Design number of occupants; often missing',
        ENERGY_STAR_SCORE FLOAT   COMMENT 'ENERGY STAR score 1-100 (higher is more efficient); often missing',
        EUI_REPORTED      FLOAT   COMMENT 'Energy use intensity reported by the data donor from utility bills outside this dataset; may disagree with EUI computed from METER_READINGS',
        LEED_LEVEL        VARCHAR COMMENT 'LEED certification level; often missing'
    ) COMMENT = 'One row per building: 1,636 non-residential buildings across 19 sites (Building Data Genome Project 2)'""",
    f"""CREATE OR REPLACE TABLE METER_READINGS (
        BUILDING_ID VARCHAR       COMMENT 'Building id; joins to BUILDINGS.BUILDING_ID',
        METER       VARCHAR       COMMENT 'Meter type: electricity, chilledwater, steam, hotwater, gas, water, irrigation, solar',
        TS          TIMESTAMP_NTZ COMMENT 'Start of the hour, in the LOCAL time of the building site (not UTC)',
        READING     FLOAT         COMMENT 'Consumption during that hour, in the unit given by UNIT',
        UNIT        VARCHAR       COMMENT 'kWh for energy meters; liters for water and irrigation. Never sum readings with different units'
    ) COMMENT = 'Hourly meter readings, 2016-01-01 to 2017-12-31, outliers removed. Long format: one row per building, meter and hour. Missing hours have no row (gaps are not zeros).'""",
    f"""CREATE OR REPLACE TABLE WEATHER (
        TS                     TIMESTAMP_NTZ COMMENT 'Start of the hour, local site time',
        SITE_ID                VARCHAR COMMENT 'Site id; joins to BUILDINGS.SITE_ID',
        AIR_TEMPERATURE_C      FLOAT COMMENT 'Outdoor air temperature, degrees Celsius',
        DEW_TEMPERATURE_C      FLOAT COMMENT 'Dew point, degrees Celsius',
        CLOUD_COVERAGE_OKTAS   FLOAT COMMENT 'Cloud cover in oktas (0-9)',
        PRECIP_DEPTH_1H_MM     FLOAT COMMENT 'Precipitation in the last hour, mm (-1 means trace)',
        SEA_LEVEL_PRESSURE_HPA FLOAT COMMENT 'Sea level pressure, hPa',
        WIND_DIRECTION_DEG     FLOAT COMMENT 'Wind direction, degrees',
        WIND_SPEED_MS          FLOAT COMMENT 'Wind speed, m/s'
    ) COMMENT = 'Hourly weather per site from the nearest station, 2016-2017'""",
]


def setup(cur) -> None:
    for stmt in [
        f"CREATE WAREHOUSE IF NOT EXISTS {WH} WAREHOUSE_SIZE = XSMALL AUTO_SUSPEND = 60 AUTO_RESUME = TRUE",
        f"CREATE DATABASE IF NOT EXISTS {DB}",
        f"CREATE SCHEMA IF NOT EXISTS {DB}.{SCHEMA}",
        f"USE SCHEMA {DB}.{SCHEMA}",
        *DDL,
    ]:
        cur.execute(stmt)


def grant_reader(cur, user: str) -> None:
    """SELECT-only role for the agent; FUTURE grants cover tables recreated later."""
    for stmt in [
        f"CREATE ROLE IF NOT EXISTS {AGENT_ROLE}",
        f"GRANT USAGE ON WAREHOUSE {WH} TO ROLE {AGENT_ROLE}",
        f"GRANT USAGE ON DATABASE {DB} TO ROLE {AGENT_ROLE}",
        f"GRANT USAGE ON SCHEMA {DB}.{SCHEMA} TO ROLE {AGENT_ROLE}",
        f"GRANT SELECT ON ALL TABLES IN SCHEMA {DB}.{SCHEMA} TO ROLE {AGENT_ROLE}",
        f"GRANT SELECT ON FUTURE TABLES IN SCHEMA {DB}.{SCHEMA} TO ROLE {AGENT_ROLE}",
        f'GRANT ROLE {AGENT_ROLE} TO USER "{user}"',
    ]:
        cur.execute(stmt)


def upload(conn, df: pd.DataFrame, table: str) -> int:
    df = df.copy()
    df.columns = [c.upper() for c in df.columns]
    # use_logical_type keeps pandas datetimes as real timestamps instead of
    # epoch integers that would land in TIMESTAMP_NTZ as wrong dates.
    ok, _, nrows, _ = write_pandas(conn, df, table, quote_identifiers=False,
                                   use_logical_type=True, chunk_size=2_000_000)
    if not ok:
        raise RuntimeError(f"write_pandas failed for {table}")
    return nrows


def main() -> None:
    conn = connect(with_database=False)
    cur = conn.cursor()
    setup(cur)
    # The SQL user name can differ from the login name (SSO sign-ups log in with
    # their email), so ask the session instead of trusting the configured login.
    cur.execute("SELECT CURRENT_USER()")
    grant_reader(cur, cur.fetchone()[0])

    p = config.PROCESSED_DIR
    print(f"BUILDINGS       {upload(conn, pd.read_parquet(p / 'buildings.parquet'), 'BUILDINGS'):>12,}", flush=True)
    print(f"WEATHER         {upload(conn, pd.read_parquet(p / 'weather.parquet'), 'WEATHER'):>12,}", flush=True)
    total = 0
    for f in sorted((p / "meter_readings").glob("*.parquet")):
        n = upload(conn, pd.read_parquet(f), "METER_READINGS")
        total += n
        print(f"METER_READINGS  {n:>12,}  ({f.stem})", flush=True)
    print(f"METER_READINGS  {total:>12,}  total")

    # Verify from the warehouse side, not from what the client believes it sent.
    for table in ["BUILDINGS", "WEATHER", "METER_READINGS"]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"check {table}: {cur.fetchone()[0]:,} rows in Snowflake")
    conn.close()


if __name__ == "__main__":
    main()
