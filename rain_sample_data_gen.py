import pandas as pd
import numpy as np
from datetime import date

# Monthly climate profiles for Bangladesh (South Asia)
# (temp_min, temp_max, humidity_min, humidity_max,
#  pressure_min, pressure_max, wind_min, wind_max,
#  rain_probability, rain_scale_mm)
_PROFILE = {
    1:  (12, 22, 40, 60,  1012, 1025,  5, 15, 0.08,  3),  # Jan — dry winter
    2:  (15, 26, 40, 65,  1008, 1020,  5, 18, 0.10,  4),  # Feb
    3:  (20, 32, 50, 72,  1005, 1018,  8, 22, 0.20,  8),  # Mar — pre-monsoon
    4:  (25, 36, 60, 82,  1000, 1015, 10, 28, 0.30, 12),  # Apr — thunderstorms
    5:  (26, 36, 70, 87,   998, 1012, 12, 30, 0.40, 15),  # May — pre-monsoon peak
    6:  (27, 34, 85, 95,   993, 1005, 18, 40, 0.75, 25),  # Jun — monsoon starts
    7:  (27, 33, 87, 97,   990, 1003, 20, 45, 0.82, 30),  # Jul — monsoon peak
    8:  (27, 33, 85, 95,   992, 1004, 18, 40, 0.78, 28),  # Aug — monsoon
    9:  (27, 33, 80, 93,   995, 1007, 15, 35, 0.65, 22),  # Sep — monsoon
    10: (24, 32, 65, 82,  1000, 1015,  8, 22, 0.30, 12),  # Oct — post-monsoon
    11: (18, 28, 50, 72,  1007, 1020,  5, 18, 0.12,  5),  # Nov
    12: (12, 22, 40, 62,  1012, 1025,  5, 15, 0.06,  3),  # Dec — dry winter
}


def generate_rainfall_data(num_days: int) -> pd.DataFrame:
    np.random.seed(42)

    yesterday = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    max_days = (date.today() - date(1678, 1, 1)).days
    if num_days > max_days:
        raise ValueError(
            f"Requested {num_days} days exceeds the maximum supported range of {max_days} days "
            f"({max_days // 30} months) due to pandas date limits."
        )

    dates   = pd.date_range(end=yesterday, periods=num_days, freq='D')
    months  = dates.month

    # Extract per-day profile values from monthly table
    t_min  = np.array([_PROFILE[m][0] for m in months], dtype=float)
    t_max  = np.array([_PROFILE[m][1] for m in months], dtype=float)
    h_min  = np.array([_PROFILE[m][2] for m in months], dtype=float)
    h_max  = np.array([_PROFILE[m][3] for m in months], dtype=float)
    p_min  = np.array([_PROFILE[m][4] for m in months], dtype=float)
    p_max  = np.array([_PROFILE[m][5] for m in months], dtype=float)
    w_min  = np.array([_PROFILE[m][6] for m in months], dtype=float)
    w_max  = np.array([_PROFILE[m][7] for m in months], dtype=float)
    r_prob = np.array([_PROFILE[m][8] for m in months], dtype=float)
    r_scale= np.array([_PROFILE[m][9] for m in months], dtype=float)

    rnd = np.random.random

    temperature = np.round(t_min + rnd(num_days) * (t_max - t_min), 1)
    humidity    = np.round(h_min + rnd(num_days) * (h_max - h_min), 1)
    pressure    = np.round(p_min + rnd(num_days) * (p_max - p_min), 1)
    wind_speed  = np.round(w_min + rnd(num_days) * (w_max - w_min), 1)

    # Rain: decide if it rains (by monthly probability), then how much
    rains_today = np.random.random(num_days) < r_prob
    raw_amounts = np.random.exponential(scale=r_scale, size=num_days)
    rainfall_mm = np.where(rains_today, np.round(raw_amounts, 1), 0.0)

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
    df = generate_rainfall_data(365)
    print(df.tail(10).to_string(index=False))
