"""
Multi-race generalization study: runs the rolling race-local trend
forecast across every driver, every event, across 2022-2024, and
aggregates results to test whether the method generalizes beyond
a single case study (HAM at Silverstone).
"""

import os
import time
import traceback
import pandas as pd
import numpy as np
import fastf1

from src.processing import build_race_pace_dataset
from src.modeling import run_rolling_forecast, evaluate_rolling_forecast


def setup_cache():
    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)


def run_single_driver_race(year: int, event: str, driver: str,
                            forecast_window: int = 10, min_known_laps: int = 3):
    """
    Runs the rolling forecast for one driver at one race.
    Returns a per-laps_ahead evaluation DataFrame with year/event/driver
    columns attached, or None if it couldn't run.
    """
    try:
        race_session = fastf1.get_session(year, event, 'R')
        race_session.load(telemetry=False, weather=True, messages=True)
        race_df = build_race_pace_dataset(race_session)
    except Exception as e:
        print(f"    ❌ Failed to load {year} {event}: {e}")
        return None

    if len(race_df) == 0:
        return None

    driver_df = race_df[race_df['driver'] == driver]
    if len(driver_df) == 0:
        return None

    try:
        rolling_df = run_rolling_forecast(
            driver_df, forecast_window=forecast_window, min_known_laps=min_known_laps
        )
    except Exception as e:
        print(f"    ❌ Rolling forecast failed for {driver} at {year} {event}: {e}")
        return None

    if len(rolling_df) == 0:
        return None

    eval_df = evaluate_rolling_forecast(rolling_df)
    if len(eval_df) == 0:
        return None

    eval_df['year'] = year
    eval_df['event'] = event
    eval_df['driver'] = driver

    return eval_df


def get_all_drivers_for_race(year: int, event: str) -> list:
    """
    Loads the race session (laps only, no weather/telemetry needed)
    to get the list of drivers who actually participated.
    """
    try:
        race_session = fastf1.get_session(year, event, 'R')
        race_session.load(telemetry=False, weather=False, messages=False)
        return race_session.laps['Driver'].unique().tolist()
    except Exception as e:
        print(f"  ❌ Could not load driver list for {year} {event}: {e}")
        return []


def run_generalization_study(years: list = [2022, 2023, 2024],
                              forecast_window: int = 10,
                              min_known_laps: int = 3,
                              save_path: str = None) -> pd.DataFrame:
    """
    Full generalization study: for every year, every event in that
    year's schedule, every driver who raced, runs the rolling forecast
    and collects per-laps_ahead evaluation results.

    Returns a combined long-format DataFrame:
        year, event, driver, laps_ahead, mae, rmse, r2, mape, accuracy_pct, n

    This can then be aggregated (grouped by laps_ahead, or by driver,
    or by track) to answer generalization questions.
    """
    setup_cache()
    all_results = []

    total_runs = 0
    successful_runs = 0
    failed_runs = 0

    for year in years:
        print(f"\n{'='*60}")
        print(f"Season {year}")
        print(f"{'='*60}")

        try:
            schedule = fastf1.get_event_schedule(year)
        except Exception as e:
            print(f"  ❌ Could not load {year} schedule: {e}")
            continue

        for round_number in schedule['RoundNumber']:
            if round_number == 0:
                continue

            event_name = schedule[schedule['RoundNumber'] == round_number]['EventName'].values[0]
            print(f"\n  Round {round_number}: {event_name} ({year})")

            drivers = get_all_drivers_for_race(year, event_name)
            if len(drivers) == 0:
                print(f"    ⚠️ No drivers found, skipping event")
                continue

            print(f"    Found {len(drivers)} drivers")

            for driver in drivers:
                total_runs += 1
                result = run_single_driver_race(
                    year, event_name, driver, forecast_window, min_known_laps
                )
                if result is not None:
                    all_results.append(result)
                    successful_runs += 1
                else:
                    failed_runs += 1

            time.sleep(0.5)  # light rate-limit courtesy

    print(f"\n{'='*60}")
    print(f"Generalization study complete.")
    print(f"Total driver-race combinations attempted: {total_runs}")
    print(f"Successful: {successful_runs}  Failed/skipped: {failed_runs}")
    print(f"{'='*60}")

    if len(all_results) == 0:
        print("⚠️ No results collected.")
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)

    if save_path:
        combined.to_csv(save_path, index=False)
        print(f"\nSaved raw results to: {save_path}")

    return combined


def summarize_by_laps_ahead(combined_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates across ALL driver-race combinations, grouped by
    laps_ahead. This is the key generalization table: mean and std
    of MAE/R²/MAPE at each forecast horizon, across the whole dataset.
    """
    summary = combined_df.groupby('laps_ahead').agg(
        mae_mean=('mae', 'mean'),
        mae_std=('mae', 'std'),
        rmse_mean=('rmse', 'mean'),
        r2_mean=('r2', 'mean'),
        r2_std=('r2', 'std'),
        mape_mean=('mape', 'mean'),
        accuracy_mean=('accuracy_pct', 'mean'),
        n_races=('event', 'nunique'),
        n_observations=('n', 'sum'),
    ).reset_index()

    return summary


def summarize_by_driver(combined_df: pd.DataFrame, laps_ahead: int = 1) -> pd.DataFrame:
    """
    Aggregates by driver at a specific laps_ahead value (default: 1,
    the strongest/most reliable horizon), across all their races.
    Useful for spotting whether some drivers are systematically
    harder/easier to forecast (e.g. due to driving style consistency).
    """
    subset = combined_df[combined_df['laps_ahead'] == laps_ahead]
    summary = subset.groupby('driver').agg(
        mae_mean=('mae', 'mean'),
        mae_std=('mae', 'std'),
        r2_mean=('r2', 'mean'),
        mape_mean=('mape', 'mean'),
        n_races=('event', 'nunique'),
    ).reset_index().sort_values('mae_mean')

    return summary


def summarize_by_track(combined_df: pd.DataFrame, laps_ahead: int = 1) -> pd.DataFrame:
    """
    Aggregates by track/event at a specific laps_ahead value,
    across all drivers and years. Useful for spotting whether
    high-degradation tracks are systematically harder to forecast.
    """
    subset = combined_df[combined_df['laps_ahead'] == laps_ahead]
    summary = subset.groupby('event').agg(
        mae_mean=('mae', 'mean'),
        mae_std=('mae', 'std'),
        r2_mean=('r2', 'mean'),
        mape_mean=('mape', 'mean'),
        n_drivers=('driver', 'nunique'),
    ).reset_index().sort_values('mae_mean')

    return summary


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, 'generalization_results.csv')

    combined = run_generalization_study(
        years=[2023],
        forecast_window=10,
        min_known_laps=3,
        save_path=csv_path,
    )

    if len(combined) > 0:
        print("\n\n================ SUMMARY BY LAPS AHEAD ================")
        summary_horizon = summarize_by_laps_ahead(combined)
        print(summary_horizon.to_string(index=False))

        print("\n\n================ SUMMARY BY DRIVER (1 lap ahead) ================")
        summary_driver = summarize_by_driver(combined, laps_ahead=1)
        print(summary_driver.to_string(index=False))

        print("\n\n================ SUMMARY BY TRACK (1 lap ahead) ================")
        summary_track = summarize_by_track(combined, laps_ahead=1)
        print(summary_track.to_string(index=False))

        summary_horizon.to_csv(os.path.join(output_dir, 'summary_by_laps_ahead.csv'), index=False)
        summary_driver.to_csv(os.path.join(output_dir, 'summary_by_driver.csv'), index=False)
        summary_track.to_csv(os.path.join(output_dir, 'summary_by_track.csv'), index=False)
        print(f"\nAll summary CSVs saved to: {output_dir}")