import pandas as pd
import numpy as np
from datetime import date


def generate_rainfall_data(num_days: int) -> pd.DataFrame:
    np.random.seed(42)

    # Dates end yesterday — today's readings are not yet available
    yesterday = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    max_days = (date.today() - date(1678, 1, 1)).days
    if num_days > max_days:
        raise ValueError(
            f"Requested {num_days} days exceeds the maximum supported range of {max_days} days "
            f"({max_days // 30} months) due to pandas date limits."
        )
    dates = pd.date_range(end=yesterday, periods=num_days, freq='D')

    temperature = np.round(np.random.uniform(18.0, 32.0, size=num_days), 1)
    humidity    = np.round(np.random.uniform(50.0, 95.0, size=num_days), 1)
    pressure    = np.round(np.random.uniform(998.0, 1020.0, size=num_days), 1)
    wind_speed  = np.round(np.random.uniform(5.0, 25.0, size=num_days), 1)

    raw_rain   = (humidity / 100) * np.random.exponential(scale=10.0, size=num_days)
    rainfall_mm = np.where(raw_rain < 2.0, 0.0, np.round(raw_rain, 1))

    df = pd.DataFrame({
        'date':           dates,
        'temperature_c':  temperature,
        'humidity_pct':   humidity,
        'pressure_hpa':   pressure,
        'wind_speed_kmh': wind_speed,
        'rainfall_mm':    rainfall_mm,
    })

    return df


if __name__ == "__main__":
    df = generate_rainfall_data(30)
    print(df.tail(10).to_string(index=False))
