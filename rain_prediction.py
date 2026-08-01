import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

DEFAULT_CSV = "rainfall_data.csv"

FEATURES = [
    'rain_yesterday', 'rain_2days_ago', 'rain_7day_avg',
    'temp_yesterday', 'humidity_yesterday', 'pressure_yesterday', 'wind_yesterday',
    'day_of_year', 'month',
]


def predict_today(csv_path: str = DEFAULT_CSV) -> tuple[float, float]:
    """Returns (predicted_mm, chance_of_rain_percent)."""
    df = pd.read_csv(csv_path, parse_dates=['date'])

    # Rainfall lag features
    df['rain_yesterday'] = df['rainfall_mm'].shift(1)
    df['rain_2days_ago'] = df['rainfall_mm'].shift(2)
    df['rain_7day_avg']  = df['rainfall_mm'].shift(1).rolling(window=7).mean()

    # Weather lag features (yesterday's readings used as proxy for today)
    df['temp_yesterday']      = df['temperature_c'].shift(1)
    df['humidity_yesterday']  = df['humidity_pct'].shift(1)
    df['pressure_yesterday']  = df['pressure_hpa'].shift(1)
    df['wind_yesterday']      = df['wind_speed_kmh'].shift(1)

    # Date features
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month']       = df['date'].dt.month
    df = df.dropna()

    X = df[FEATURES]
    y_amount = df['rainfall_mm']
    y_rain   = (df['rainfall_mm'] > 0).astype(int)  # 1 = rained, 0 = dry

    regressor  = HistGradientBoostingRegressor()
    classifier = HistGradientBoostingClassifier()
    regressor.fit(X, y_amount)
    classifier.fit(X, y_rain)

    # Derive today's features from the last row of historical data
    today    = pd.Timestamp.today()
    last_row = df.iloc[-1]

    today_features = pd.DataFrame([{
        'rain_yesterday':     last_row['rainfall_mm'],
        'rain_2days_ago':     df.iloc[-2]['rainfall_mm'],
        'rain_7day_avg':      df['rainfall_mm'].tail(7).mean(),
        'temp_yesterday':     last_row['temperature_c'],
        'humidity_yesterday': last_row['humidity_pct'],
        'pressure_yesterday': last_row['pressure_hpa'],
        'wind_yesterday':     last_row['wind_speed_kmh'],
        'day_of_year':        today.dayofyear,
        'month':              today.month,
    }])

    predicted_mm    = float(regressor.predict(today_features)[0])
    chance_of_rain  = float(classifier.predict_proba(today_features)[0][1]) * 100

    return predicted_mm, chance_of_rain


if __name__ == "__main__":
    predicted_mm, chance = predict_today()
    print(f"Chance of Rain Today:          {chance:.1f}%")
    print(f"Predicted Rainfall for Today:  {predicted_mm:.2f} mm")
    print("Note: temperature, humidity, pressure and wind speed are based on yesterday's readings.")
