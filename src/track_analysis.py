"""
Correlates per-track degradation severity/lap-time variance against
the generalization study's per-track MAE/R² results, to test whether
poor R² at certain tracks is explained by how volatile/severe
degradation is there.
"""

import os
import numpy as np
import pandas as pd
import fastf1
from scipy.stats import pearsonr, spearmanr

from src.processing import build_race_pace_dataset


def setup_cache():
    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)


def compute_track_degradation_metrics(year: int, event: str) -> dict:
    """
    Computes several per-track severity/variance metrics from race data:
      - lap_time_std: overall lap time standard deviation (raw variance)
      - lap_time_cv: coefficient of variation (std/mean) - normalizes
        for tracks with naturally longer/shorter lap times
      - mean_stint_degradation_slope: average within-stint pace decline
        (seconds/lap), across all drivers/stints - a direct severity measure
      - degradation_slope_std: how much that slope varies across
        drivers/stints - volatility/unpredictability of degradation
    """
    try:
        session = fastf1.get_session(year, event, 'R')
        session.load(telemetry=False, weather=True, messages=True)
        race_df = build_race_pace_dataset(session)
    except Exception as e:
        print(f"  ❌ Failed to load {year} {event}: {e}")
        return None

    if len(race_df) == 0:
        return None

    lap_time_std = race_df['actual_pace'].std()
    lap_time_mean = race_df['actual_pace'].mean()
    lap_time_cv = lap_time_std / lap_time_mean if lap_time_mean > 0 else np.nan

    # Per-stint degradation slope: fit a simple linear trend within
    # each driver's stint, collect the slopes
    slopes = []
    for (driver, stint), group in race_df.groupby(['driver', 'stint']):
        if len(group) < 5:
            continue
        group = group.sort_values('tyre_age')
        try:
            slope = np.polyfit(group['tyre_age'], group['actual_pace'], 1)[0]
            slopes.append(slope)
        except Exception:
            continue

    if len(slopes) == 0:
        mean_slope = np.nan
        slope_std = np.nan
    else:
        mean_slope = np.mean(slopes)
        slope_std = np.std(slopes)

    return {
        'year': year,
        'event': event,
        'lap_time_std': lap_time_std,
        'lap_time_cv': lap_time_cv,
        'mean_stint_degradation_slope': mean_slope,
        'degradation_slope_std': slope_std,
        'n_stints': len(slopes),
    }


def build_track_metrics_table(years: list, events: list = None) -> pd.DataFrame:
    """
    Computes degradation/variance metrics for every (year, event)
    combination. If events is None, pulls the full schedule for
    each year.
    """
    setup_cache()
    results = []

    for year in years:
        if events is not None:
            event_list = events
        else:
            schedule = fastf1.get_event_schedule(year)
            event_list = schedule[schedule['RoundNumber'] > 0]['EventName'].tolist()

        for event in event_list:
            print(f"  Computing metrics for {year} {event}...")
            metrics = compute_track_degradation_metrics(year, event)
            if metrics is not None:
                results.append(metrics)

    return pd.DataFrame(results)


def correlate_with_generalization_results(track_metrics_df: pd.DataFrame,
                                            generalization_summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merges track degradation metrics with the per-track MAE/R² summary
    from the generalization study (summarize_by_track output), then
    computes correlations between severity/variance metrics and
    model performance.

    generalization_summary_df must have columns: event, mae_mean, r2_mean
    track_metrics_df must have columns: event, lap_time_std, lap_time_cv,
        mean_stint_degradation_slope, degradation_slope_std
    """
    merged = track_metrics_df.merge(generalization_summary_df, on='event', how='inner')

    if len(merged) < 4:
        print("⚠️ Not enough matched tracks to compute meaningful correlations.")
        return merged

    metrics_to_test = ['lap_time_std', 'lap_time_cv',
                        'mean_stint_degradation_slope', 'degradation_slope_std']
    targets = ['mae_mean', 'r2_mean']

    print("\n================ CORRELATION RESULTS ================")
    for metric in metrics_to_test:
        for target in targets:
            valid = merged[[metric, target]].dropna()
            if len(valid) < 4:
                continue
            pearson_r, pearson_p = pearsonr(valid[metric], valid[target])
            spearman_r, spearman_p = spearmanr(valid[metric], valid[target])
            print(f"{metric} vs {target}:")
            print(f"  Pearson  r={pearson_r:.3f}  p={pearson_p:.3f}")
            print(f"  Spearman r={spearman_r:.3f}  p={spearman_p:.3f}")
            sig = "significant" if pearson_p < 0.05 else "not significant"
            print(f"  ({sig} at p<0.05)\n")
    print("====================================================")

    return merged


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # 1. Compute track degradation/variance metrics for 2023
    track_metrics = build_track_metrics_table(years=[2023])
    track_metrics_path = os.path.join(output_dir, 'track_degradation_metrics.csv')
    track_metrics.to_csv(track_metrics_path, index=False)
    print(f"\nSaved track metrics to: {track_metrics_path}")
    print(track_metrics.to_string(index=False))

    # 2. Load the existing per-track summary from the generalization study
    summary_track_path = os.path.join(output_dir, 'summary_by_track.csv')
    if not os.path.exists(summary_track_path):
        print(f"\n⚠️ {summary_track_path} not found. Run src/generalization.py first.")
    else:
        generalization_summary = pd.read_csv(summary_track_path)

        # 3. Correlate
        merged = correlate_with_generalization_results(track_metrics, generalization_summary)

        merged_path = os.path.join(output_dir, 'track_metrics_correlation.csv')
        merged.to_csv(merged_path, index=False)
        print(f"\nSaved merged/correlation table to: {merged_path}")