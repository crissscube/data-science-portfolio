"""Central configuration for the text-to-SQL agent.

Every tunable lives here so an evaluation run is fully described by this file
plus the git commit.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# utf-8-sig tolerates the byte-order mark PowerShell prepends to text files.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", encoding="utf-8-sig")

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

# --- Source data: Building Data Genome Project 2 (CC BY-SA 4.0) ---
# Hourly meter readings for ~1,600 non-residential buildings, 2016-2017.
# Files live in Git LFS, so they are fetched from the media endpoint.
BDG2_BASE_URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/master/data"
)
BDG2_FILES = {
    "metadata.csv": "metadata/metadata.csv",
    "weather.csv": "weather/weather.csv",
    "electricity_cleaned.csv": "meters/cleaned/electricity_cleaned.csv",
    "chilledwater_cleaned.csv": "meters/cleaned/chilledwater_cleaned.csv",
    "steam_cleaned.csv": "meters/cleaned/steam_cleaned.csv",
    "hotwater_cleaned.csv": "meters/cleaned/hotwater_cleaned.csv",
    "gas_cleaned.csv": "meters/cleaned/gas_cleaned.csv",
    "water_cleaned.csv": "meters/cleaned/water_cleaned.csv",
    "irrigation_cleaned.csv": "meters/cleaned/irrigation_cleaned.csv",
    "solar_cleaned.csv": "meters/cleaned/solar_cleaned.csv",
}

# --- Snowflake ---
# Credentials come from .env only; the file is gitignored.
SNOWFLAKE_ACCOUNT = os.getenv("SNOWFLAKE_ACCOUNT", "")
SNOWFLAKE_USER = os.getenv("SNOWFLAKE_USER", "")
# Key-pair auth: new accounts require MFA for password logins, which blocks
# unattended scripts. The private key stays on disk and is gitignored.
SNOWFLAKE_PRIVATE_KEY_PATH = PROJECT_ROOT / os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH", "keys/snowflake_key.p8")
SNOWFLAKE_WAREHOUSE = os.getenv("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH")
SNOWFLAKE_DATABASE = os.getenv("SNOWFLAKE_DATABASE", "BUILDINGS")
SNOWFLAKE_SCHEMA = os.getenv("SNOWFLAKE_SCHEMA", "BDG2")

# --- LLM providers ---
# Same hybrid strategy as project 11: iterate for free on a local model,
# pay for the frontier model only on the final comparison run.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" | "claude"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")  # or claude-sonnet-5-5 via --model
# Effort set explicitly so both Claude models think the same amount
# (Haiku 5.5 defaults to medium, Sonnet 5.5 to high).
CLAUDE_EFFORT = "medium"
# USD per million tokens (input, output), first-party API, as of 2026-12.
# Used only to report what each run cost.
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Guards on every model call, identical for both providers.
# Added after the first full local run, where on q20 qwen fell into a repetition
# loop and wrote 42,077 tokens in one reply (44 min). The timeout is a safety net
# so that a model server that stops answering cannot stall a run forever.
MAX_OUTPUT_TOKENS = 2048   # a normal reply is 50-800 tokens; more means a loop
LLM_TIMEOUT_S = 600        # one model call; on CPU a 2,048-token reply takes ~4 min
# Claude reasons before it answers and that reasoning counts toward the cap,
# so 2,048 could cut a reply in the middle of a tool call.
CLAUDE_MAX_OUTPUT_TOKENS = 16000
