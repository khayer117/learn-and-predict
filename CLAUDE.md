# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A Python ML project that generates synthetic rainfall data, trains a Gradient Boosting model, and predicts today's rainfall. Driven by a single app entry point.

## Setup

```powershell
# Create and activate virtual environment (Windows)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Running the App

```bash
# Main entry point — interactive prompts guide the full flow
python learn_and_predict_app.py

# Run individual modules standalone
python rain_sample_data_gen.py   # prints last 10 rows of 30-day generated data
python rain_prediction.py        # predicts using existing rainfall_data.csv
```

## Architecture

**`learn_and_predict_app.py`** — Orchestrator. Prompts for number of months, generates sample data, saves to `rainfall_data.csv`, previews the last 5 rows, then (on confirmation) calls the predictor and prints today's result.

**`rain_sample_data_gen.py`** — Exposes `generate_rainfall_data(num_days) -> DataFrame`. Generates synthetic daily weather data (temperature, humidity, pressure, wind speed, rainfall) ending yesterday, using a Bangladesh (South Asia) seasonal climate profile. Each month has its own temperature range, humidity range, pressure range, wind range, rain probability, and rain intensity defined in the `_PROFILE` dict. Dates go up to yesterday because today's readings are not yet available.

**`rain_prediction.py`** — Exposes `predict_today(csv_path) -> tuple[float, float]` returning `(predicted_mm, chance_of_rain_percent)`. Trains two models on the same 9 features: a `HistGradientBoostingRegressor` for rainfall amount and a `HistGradientBoostingClassifier` for chance of rain (`predict_proba` on whether `rainfall_mm > 0`). Today's input features are auto-derived from the CSV tail — weather columns (temperature, humidity, pressure, wind speed) use yesterday's readings as a proxy since today's are not yet available.

## Key Data Contract

Both modules share the same CSV schema. Required columns: `date` (parseable datetime) and `rainfall_mm` (float, mm). The shared output file is `rainfall_data.csv`, written by the app on each run.
