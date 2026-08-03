# Learn & Predict (Rainfall)

A Python command-line app that generates synthetic historical rainfall data modeled on the **Bangladesh (South Asia) climate**, trains machine learning models on it, and predicts today's chance of rain and expected rainfall amount.

## How It Works

1. You provide a number of months — the app generates that many days of synthetic weather data ending yesterday (skip data preparation if real data available)
2. A **Gradient Boosting Regressor** is trained to predict rainfall amount (mm)
3. A **Gradient Boosting Classifier** is trained to predict chance of rain (%)
4. Both models use 9 features derived from the historical data to produce today's prediction

## Location Profile — Bangladesh, South Asia

Synthetic data follows Bangladesh's real seasonal patterns:

| Season | Months | Rainfall | Humidity |
|---|---|---|---|
| Monsoon | Jun–Sep | Heavy (22–29 rain days/month) | 80–97% |
| Post-monsoon | Oct–Nov | Tapering off | 50–82% |
| Dry winter | Dec–Feb | Very little (0–3 rain days/month) | 40–65% |
| Pre-monsoon | Mar–May | Rising, thunderstorms | 50–87% |

## Features Used for Prediction

| Feature | Description |
|---|---|
| `rain_yesterday` | Rainfall (mm) yesterday |
| `rain_2days_ago` | Rainfall (mm) two days ago |
| `rain_7day_avg` | 7-day rolling average rainfall |
| `temp_yesterday` | Temperature (°C) yesterday |
| `humidity_yesterday` | Humidity (%) yesterday |
| `pressure_yesterday` | Atmospheric pressure (hPa) yesterday |
| `wind_yesterday` | Wind speed (km/h) yesterday |
| `day_of_year` | Day of year (1–365) |
| `month` | Month (1–12) |

> **Note:** Weather features (temperature, humidity, pressure, wind speed) use yesterday's readings as a proxy since today's values are not yet available at prediction time.

## Setup

```bash
# Clone the repository
git clone <repo-url>
cd learn-and-predict

# Create and activate virtual environment (Windows)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run the app

```bash
python learn_and_predict_app.py
```

**Example session:**

```
============================================================
  Rain Learn & Predict App
============================================================
  This app generates synthetic historical rainfall data,
  trains a Gradient Boosting model on it, and predicts
  today's expected rainfall in millimetres (mm).
============================================================

Enter number of months to generate sample data: 6

  Generating 180 days of sample rainfall data...
  180 rows saved to 'rainfall_data.csv' (2026-02-03 to 2026-08-01)

  Last 5 rows of generated data:
      date  temperature_c  humidity_pct  rainfall_mm
2026-07-28           30.9          89.2          6.6
2026-07-29           19.2          86.2         12.7
2026-07-30           20.7          58.4          0.0
2026-07-31           18.6          90.2          8.8
2026-08-01           22.6          74.3          0.0

Run today's rainfall prediction? (y/n): y

  Training model and predicting...

  Chance of Rain Today:         51.8%
  Predicted Rainfall for Today: 1.88 mm
  Note: temperature, humidity, pressure and wind speed are based on yesterday's readings.
```

### Run modules individually

```bash
# Generate and preview 30 days of sample data
python rain_sample_data_gen.py

# Predict using an existing rainfall_data.csv
python rain_prediction.py
```

## Project Structure

```
learn-and-predict/
├── learn_and_predict_app.py   # Main entry point
├── rain_sample_data_gen.py    # Synthetic data generator
├── rain_prediction.py         # ML models and prediction logic
├── requirements.txt           # Python dependencies
└── rainfall_data.csv          # Generated on each app run (not committed)
```

## Requirements

- Python 3.10+
- pandas
- numpy
- scikit-learn
