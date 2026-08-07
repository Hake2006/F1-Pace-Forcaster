import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from src.plotting import plot_forecast_comparison


def fit_race_local_trend(race_df: pd.DataFrame, horizon_origin: int):
    """
    Fits a simple linear trend using ONLY the observed race laps
    (up to horizon_origin), anchoring the baseline directly to the
    actual race conditions being forecast from.

    Returns (a, b) for y = a * tyre_age + b, or None if insufficient data.
    """
    known = race_df[race_df['lap'] <= horizon_origin]
    if len(known) < 3:
        return None

    def curve(x, a, b):
        return a * x + b

    popt, _ = curve_fit(curve, known['tyre_age'], known['actual_pace'], maxfev=5000)
    print(f"    Race-local trend fit on {len(known)} laps: "
          f"slope={popt[0]:.4f}s/lap, intercept={popt[1]:.4f}s")
    return popt


def base_deg_curve_local(x, popt):
    """Evaluates the race-local linear trend: y = a * x + b."""
    a, b = popt
    return a * x + b


def forecast_race_local_trend(race_df: pd.DataFrame, horizon_origin: int = 10,
                               forecast_window: int = 5):
    """
    Fits a race-local linear trend using laps up to horizon_origin,
    then forecasts the next forecast_window laps using that trend
    alone (no ML residual layer - this consistently outperformed
    persistence and ML-based approaches in testing).
    """
    race_df = race_df.copy()

    trend_params = fit_race_local_trend(race_df, horizon_origin)
    if trend_params is None:
        print(f"  Insufficient laps before horizon to fit a race-local trend.")
        return race_df, pd.DataFrame()

    race_df['base_profile_pred'] = base_deg_curve_local(race_df['tyre_age'], trend_params)

    if forecast_window is not None:
        forecast_df = race_df[
            (race_df['lap'] > horizon_origin) &
            (race_df['lap'] <= horizon_origin + forecast_window)
        ].copy()
    else:
        forecast_df = race_df[race_df['lap'] > horizon_origin].copy()

    if len(forecast_df) == 0:
        print(f"  No laps available in forecast window")
        return race_df, pd.DataFrame()

    forecast_df['forecast_pace'] = forecast_df['base_profile_pred']

    return race_df, forecast_df


def evaluate_forecast(forecast_df: pd.DataFrame) -> dict:
    """
    Computes MAE, RMSE, R², and MAPE-based percentage accuracy between
    actual and forecasted pace, excluding Safety Car laps (anomalous,
    not representative of model skill).
    """
    eval_subset = forecast_df[forecast_df['is_sc_active'] == 0]
    if len(eval_subset) == 0:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan,
                'mape': np.nan, 'accuracy_pct': np.nan, 'n': 0}

    actual = eval_subset['actual_pace']
    predicted = eval_subset['forecast_pace']

    mae = mean_absolute_error(actual, predicted)
    rmse = root_mean_squared_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    mape = (np.abs((actual - predicted) / actual)).mean() * 100
    accuracy_pct = 100 - mape

    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'accuracy_pct': accuracy_pct,
        'n': len(eval_subset),
    }

def run_rolling_forecast(race_df: pd.DataFrame, forecast_window: int = 10,
                          min_known_laps: int = 3) -> pd.DataFrame:
    """
    Simulates a live rolling forecast: at every lap t (starting once
    min_known_laps have been observed), fits a race-local trend using
    laps 1..t, then forecasts laps t+1 through t+forecast_window -
    but ONLY within the current stint. If a pit stop occurs before
    reaching forecast_window laps ahead, the forecast stops at the
    last lap of the current stint, since tyre_age resets and the
    compound may change at the pit stop - the trend fit on the old
    stint has no basis for predicting the new one.

    Returns a long-format DataFrame with one row per (origin_lap,
    target_lap) forecast, so you can evaluate error as a function of
    "how many laps ahead was this prediction."

    Columns: origin_lap, target_lap, laps_ahead, actual_pace,
             forecast_pace, is_sc_active, stint, hit_stint_boundary
    """
    race_df = race_df.sort_values('lap').reset_index(drop=True)
    max_lap = race_df['lap'].max()

    all_forecasts = []

    for origin_lap in range(min_known_laps, max_lap):
        trend_params = fit_race_local_trend(race_df, origin_lap)
        if trend_params is None:
            continue

        # Determine which stint the origin lap belongs to
        origin_row = race_df[race_df['lap'] == origin_lap]
        if len(origin_row) == 0:
            continue
        origin_stint = origin_row['stint'].values[0]

        # Candidate future laps within the raw forecast_window
        candidate_laps = race_df[
            (race_df['lap'] > origin_lap) &
            (race_df['lap'] <= origin_lap + forecast_window)
        ].copy()

        if len(candidate_laps) == 0:
            continue

        # Only keep laps that are STILL in the same stint as the origin -
        # this is what prevents forecasting across a pit stop / tyre change
        target_laps = candidate_laps[candidate_laps['stint'] == origin_stint].copy()

        hit_stint_boundary = len(target_laps) < len(candidate_laps)

        if len(target_laps) == 0:
            continue

        target_laps['forecast_pace'] = base_deg_curve_local(target_laps['tyre_age'], trend_params)
        target_laps['origin_lap'] = origin_lap
        target_laps['laps_ahead'] = target_laps['lap'] - origin_lap
        target_laps['hit_stint_boundary'] = hit_stint_boundary

        all_forecasts.append(target_laps[[
            'origin_lap', 'lap', 'laps_ahead', 'actual_pace',
            'forecast_pace', 'is_sc_active', 'stint', 'hit_stint_boundary'
        ]].rename(columns={'lap': 'target_lap'}))

    if len(all_forecasts) == 0:
        return pd.DataFrame()

    return pd.concat(all_forecasts, ignore_index=True)


def evaluate_rolling_forecast(rolling_df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluates rolling forecast accuracy BY laps_ahead - i.e. how does
    error grow as you forecast further into the future? Returns a
    DataFrame with one row per laps_ahead value and its MAE/RMSE/R²/
    MAPE/Accuracy%.
    """
    results = []
    for laps_ahead, group in rolling_df.groupby('laps_ahead'):
        clean = group[group['is_sc_active'] == 0]
        if len(clean) < 2:
            continue

        actual = clean['actual_pace']
        predicted = clean['forecast_pace']

        mae = mean_absolute_error(actual, predicted)
        rmse = root_mean_squared_error(actual, predicted)
        r2 = r2_score(actual, predicted)
        mape = (np.abs((actual - predicted) / actual)).mean() * 100
        accuracy_pct = 100 - mape

        results.append({
            'laps_ahead': laps_ahead,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'accuracy_pct': accuracy_pct,
            'n': len(clean),
        })

    return pd.DataFrame(results).sort_values('laps_ahead').reset_index(drop=True)

def run_pipeline_for_event(year: int, event: str, driver: str = None,
                            horizon_origin: int = 10, forecast_window: int = 5) -> dict:
    """
    Full pipeline for one event: load Race data, fit a race-local
    trend, forecast the next forecast_window laps, evaluate, and plot.
    """
    import fastf1
    from src.processing import build_race_pace_dataset

    race_session = fastf1.get_session(year, event, 'R')
    race_session.load(telemetry=False, weather=True, messages=True)
    race_df = build_race_pace_dataset(race_session)

    if len(race_df) == 0:
        print(f"  Skipping {year} {event}: insufficient race data")
        return None

    if driver:
        race_df = race_df[race_df['driver'] == driver]
        if len(race_df) == 0:
            print(f"  Skipping {year} {event}: no race data for driver {driver}")
            return None

    print(f"  Race compounds used by driver filter: {race_df['compound'].unique().tolist()}")
    print(f"  Forecast window: {forecast_window} laps past horizon (lap "
          f"{horizon_origin + 1} to {horizon_origin + forecast_window})")

    full_race_df, forecast_df = forecast_race_local_trend(
        race_df, horizon_origin, forecast_window
    )
    if len(forecast_df) == 0:
        print(f"  Skipping {year} {event}: no forecast produced")
        return None

    metrics = evaluate_forecast(forecast_df)
    metrics.update({'year': year, 'event': event, 'driver': driver})

    driver_label = driver if driver else "All Drivers"
    plot_forecast_comparison(
        full_race_df, forecast_df, horizon_origin,
        title=f"{driver_label} - {event} {year}: Actual vs Forecast Pace "
              f"(window={forecast_window})",
        save_as=f"forecast_{event.lower()}_{year}_{driver_label.lower()}_w{forecast_window}.png"
    )

    return metrics


if __name__ == "__main__":
    import os
    import fastf1

    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
    fastf1.Cache.enable_cache(cache_dir)

    result = run_pipeline_for_event(2023, 'Silverstone', driver='HAM', forecast_window=5)
    if result:
        print("\n--- Evaluation ---")
        print(f"MAE:  {result['mae']:.3f}s")
        print(f"RMSE: {result['rmse']:.3f}s")
        print(f"R²:   {result['r2']:.3f}")
        print(f"MAPE: {result['mape']:.2f}%")
        print(f"Accuracy: {result['accuracy_pct']:.2f}%")
        print(f"N laps evaluated: {result['n']}")