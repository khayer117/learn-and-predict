from datetime import date
from rain_sample_data_gen import generate_rainfall_data
from rain_prediction import predict_today

CSV_PATH = "rainfall_data.csv"

DESCRIPTION = """
============================================================
  Rain Learn & Predict App
============================================================
  This app generates synthetic historical rainfall data,
  trains a Gradient Boosting model on it, and predicts
  today's expected rainfall in millimetres (mm).

  Location profile: Bangladesh, South Asia
  Seasonal model:
    Jun-Sep  Monsoon       (heavy rain, high humidity)
    Oct-Nov  Post-monsoon  (tapering rain, cooling)
    Dec-Feb  Dry winter    (very little rain)
    Mar-May  Pre-monsoon   (rising heat, thunderstorms)
============================================================
"""


def get_positive_int(prompt: str) -> int:
    while True:
        value = input(prompt).strip()
        if value.isdigit() and int(value) > 0:
            return int(value)
        print("  Please enter a positive whole number.")


def confirm(prompt: str) -> bool:
    while True:
        answer = input(prompt).strip().lower()
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False
        print("  Please enter y or n.")


def main():
    print(DESCRIPTION)

    # Step 1: Get data size from user
    max_months = (date.today() - date(1678, 1, 1)).days // 30
    months = get_positive_int(f"Enter number of months to generate sample data (max {max_months}): ")
    if months > max_months:
        print(f"\n  Error: {months} months exceeds the maximum supported range of {max_months} months.")
        return
    num_days = months * 30

    # Step 2: Generate and save sample data
    print(f"\n  Generating {num_days} days of sample rainfall data (Bangladesh climate profile)...")
    df = generate_rainfall_data(num_days)
    df.to_csv(CSV_PATH, index=False)

    date_from = df['date'].iloc[0].strftime('%Y-%m-%d')
    date_to   = df['date'].iloc[-1].strftime('%Y-%m-%d')
    print(f"  {num_days} rows saved to '{CSV_PATH}' ({date_from} to {date_to})")

    # Step 3: Show preview
    print("\n  Last 5 rows of generated data:")
    print(df[['date', 'temperature_c', 'humidity_pct', 'rainfall_mm']].tail(5).to_string(index=False))

    # Step 4: Ask to predict
    print()
    if not confirm("Run today's rainfall prediction? (y/n): "):
        print("\n  Prediction skipped. Goodbye!")
        return

    # Step 5: Predict and display result
    print("\n  Training model and predicting...")
    predicted_mm, chance = predict_today(CSV_PATH)
    print(f"\n  Chance of Rain Today:         {chance:.1f}%")
    print(f"  Predicted Rainfall for Today: {predicted_mm:.2f} mm")
    print("  Note: temperature, humidity, pressure and wind speed are based on yesterday's readings.")
    print("\n  Done. Goodbye!")


if __name__ == "__main__":
    main()
