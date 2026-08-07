"""
F1 Live Race Pace Forecaster under Degradation
Single entrypoint: loads race data, runs a rolling race-local trend
forecast (re-fit at every lap, forecasting N laps ahead each time),
evaluates accuracy as a function of how far ahead each prediction was,
and plots the results.
"""

import os
import argparse
import fastf1

from src.processing import build_race_pace_dataset
from src.modeling import (
    run_rolling_forecast,
    evaluate_rolling_forecast,
)
from src.plotting import plot_rolling_forecast_accuracy


def setup_cache():
    cache_dir = os.path.join(os.path.dirname(__file__), 'data', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)


def run_forecast(year: int, event: str, driver: str = None,
                  forecast_window: int = 10, min_known_laps: int = 3,
                  make_plot: bool = True):
    """
    Full end-to-end rolling forecast pipeline for a single event:
      1. Load Race -> build clean pace dataset (optionally filtered to one driver)
      2. At every lap t (from min_known_laps onward), fit a race-local
         trend using laps 1..t and forecast laps t+1 through t+forecast_window
      3. Evaluate accuracy grouped by "laps ahead" (1-lap-ahead vs
         5-laps-ahead vs 10-laps-ahead, etc.), averaged across the
         whole race
      4. Plot error/R² as a function of laps ahead

    Returns the per-laps_ahead evaluation DataFrame, or None if the
    pipeline couldn't run.
    """
    print(f"\n{'='*60}")
    print(f"🏁 Rolling Forecast: {year} {event}"
          f"{f' ({driver})' if driver else ' (All Drivers)'}")
    print(f"{'='*60}")

    print("⚡ Step 1: Loading race telemetry...")
    race_session = fastf1.get_session(year, event, 'R')
    race_session.load(telemetry=False, weather=True, messages=True)
    race_df = build_race_pace_dataset(race_session)

    if driver:
        race_df = race_df[race_df['driver'] == driver]

    if len(race_df) == 0:
        print(f"  ❌ No race data{' for ' + driver if driver else ''}. Aborting.")
        return None
    print(f"  ✅ {len(race_df)} race laps loaded. "
          f"Compounds used: {race_df['compound'].unique().tolist()}")

    print(f"🔮 Step 2: Running rolling forecast "
          f"(re-fitting every lap from lap {min_known_laps} onward, "
          f"forecasting {forecast_window} laps ahead each time)...")
    rolling_df = run_rolling_forecast(
        race_df, forecast_window=forecast_window, min_known_laps=min_known_laps
    )

    if len(rolling_df) == 0:
        print(f"  ❌ No rolling forecasts produced.")
        return None

    print(f"  ✅ Generated {len(rolling_df)} individual (origin_lap -> target_lap) predictions.")

    print("📊 Step 3: Evaluating accuracy by laps-ahead...")
    eval_df = evaluate_rolling_forecast(rolling_df)

    print("\n================ ROLLING FORECAST ACCURACY ================")
    print(eval_df.to_string(
        index=False,
        formatters={
            'mae': '{:.3f}'.format,
            'rmse': '{:.3f}'.format,
            'r2': '{:.3f}'.format,
            'mape': '{:.2f}'.format,
            'accuracy_pct': '{:.2f}'.format,
        }
    ))
    print("====================================================")

    overall_mae = rolling_df[rolling_df['is_sc_active'] == 0].pipe(
        lambda df: (df['actual_pace'] - df['forecast_pace']).abs().mean()
    )
    print(f"\nOverall MAE across all horizons: {overall_mae:.3f} seconds")

    if make_plot:
        print("💾 Step 4: Generating accuracy-vs-horizon plot...")
        driver_label = driver if driver else "all"
        plot_rolling_forecast_accuracy(
            eval_df,
            title=f"{driver if driver else 'All Drivers'} - {event} {year}: "
                  f"Forecast Error vs Laps Ahead",
            save_as=f"rolling_accuracy_{event.lower()}_{year}_{driver_label.lower()}.png"
        )

    return eval_df


def main():
    parser = argparse.ArgumentParser(description="F1 Race Pace Rolling Forecaster")
    parser.add_argument('--year', type=int, default=2023, help='Season year')
    parser.add_argument('--event', type=str, default='Silverstone', help='Event name')
    parser.add_argument('--driver', type=str, default=None,
                         help='Driver code (e.g. HAM). Omit for all drivers.')
    parser.add_argument('--window', type=int, default=10,
                         help='Number of laps ahead to forecast at each rolling '
                              'step (default: 10)')
    parser.add_argument('--min-known-laps', type=int, default=3,
                         help='Minimum laps observed before the first forecast '
                              'is made (default: 3)')
    parser.add_argument('--no-plot', action='store_true',
                         help='Skip plot generation')
    args = parser.parse_args()

    setup_cache()

    run_forecast(
        year=args.year,
        event=args.event,
        driver=args.driver,
        forecast_window=args.window,
        min_known_laps=args.min_known_laps,
        make_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()