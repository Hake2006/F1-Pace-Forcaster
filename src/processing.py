import numpy as np
import pandas as pd
import fastf1


def clean_race_laps(session) -> pd.DataFrame:
    """
    Pulls raw laps from a loaded Race session and filters out
    laps that shouldn't be used for pace modeling: in/out-laps,
    laps with no time, and statistical outliers (red flags, spins).
    """
    laps = session.laps.copy()

    # Drop laps with no recorded time (red flags, DNFs mid-lap, etc.)
    laps = laps.dropna(subset=['LapTime'])

    # Drop in-laps and out-laps (pit stops distort pace badly)
    laps = laps[laps['PitInTime'].isna() & laps['PitOutTime'].isna()].copy()

    # Convert LapTime to seconds for easier filtering/modeling
    laps['lap_time_s'] = laps['LapTime'].dt.total_seconds()

    # Remove statistical outliers per driver (e.g. spins, near-red-flag laps)
    # Anything more than 107% of that driver's median lap is dropped
    def filter_driver_outliers(group):
        median = group['lap_time_s'].median()
        return group[group['lap_time_s'] <= median * 1.07]

    laps = laps.groupby('Driver', group_keys=False)[laps.columns].apply(
        filter_driver_outliers, include_groups=True
    )

    return laps.reset_index(drop=True)


def compute_traffic_factor(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Computes gap-to-car-ahead using fastf1's actual session-elapsed
    Time column directly, instead of reconstructing cumulative time
    via cumsum() on lap_time_s - the cumsum approach silently breaks
    if any laps were dropped earlier in filtering, since the running
    total would then be wrong for every subsequent lap of that driver.
    Time is fastf1's own real cumulative session time, unaffected by
    any filtering done elsewhere in the pipeline.

    A larger gap = cleaner air (traffic_factor closer to 0).
    A smaller gap = more traffic (traffic_factor closer to 1, capped).
    """
    laps = laps.copy()
    laps = laps.sort_values(['LapNumber', 'Position'])

    traffic_factors = []
    for lap_num, group in laps.groupby('LapNumber'):
        group = group.sort_values('Position')
        times_s = group['Time'].dt.total_seconds().values
        gaps = np.diff(times_s, prepend=np.nan)  # gap to car ahead, in seconds

        # gap of 0.5s or less -> factor 1.0 (heavy traffic)
        # gap of 3s+ -> factor 0.0 (clean air)
        norm = np.clip(1 - ((gaps - 0.5) / 2.5), 0, 1)
        norm = np.nan_to_num(norm, nan=0.0)  # leader has no car ahead -> clean air
        traffic_factors.extend(norm)

    laps = laps.sort_values(['LapNumber', 'Position']).reset_index(drop=True)
    laps['traffic_factor'] = traffic_factors

    return laps


def compute_sc_flag(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Flags laps run under Safety Car or Virtual Safety Car conditions.
    TrackStatus codes: 4 = Safety Car, 6/7 = VSC deployed/ending.
    """
    laps = laps.copy()

    def is_sc(status):
        if not isinstance(status, str):
            return False
        return any(code in status for code in ['4', '6', '7'])

    laps['is_sc_active'] = laps['TrackStatus'].apply(is_sc).astype(int)
    return laps


def attach_weather(laps: pd.DataFrame, session) -> pd.DataFrame:
    """
    Attaches TrackTemp to each lap by matching to the closest
    weather reading by session-relative time. Both laps['Time']
    and weather_data['Time'] are Timedeltas (session-elapsed time),
    not absolute datetimes, so we compare them as plain seconds.
    """
    laps = laps.copy()
    weather = session.weather_data

    if weather is None or len(weather) == 0:
        laps['track_temp'] = np.nan
        return laps

    weather_times_s = weather['Time'].dt.total_seconds().values
    weather_temps = weather['TrackTemp'].values

    lap_times_s = laps['Time'].dt.total_seconds().values

    track_temps = []
    for t in lap_times_s:
        idx = np.abs(weather_times_s - t).argmin()
        track_temps.append(weather_temps[idx])

    laps['track_temp'] = track_temps
    return laps


def encode_compound(laps: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes and encodes tyre compound as a numeric category,
    since RandomForestRegressor can't take raw strings.
    """
    laps = laps.copy()
    laps['compound'] = laps['Compound'].str.upper().fillna('UNKNOWN')

    compound_map = {
        'SOFT': 0,
        'MEDIUM': 1,
        'HARD': 2,
        'INTERMEDIATE': 3,
        'WET': 4,
        'UNKNOWN': -1,
    }
    laps['compound_encoded'] = laps['compound'].map(compound_map).fillna(-1).astype(int)

    return laps


def report_missing_values(df: pd.DataFrame, name: str = "dataset", raw_row_count: int = None):
    """
    Reports how many rows/values were dropped or are missing at each
    stage of processing, relative to the original raw lap count if given.
    """
    print(f"\n--- Missing Data Report: {name} ---")

    total_rows = len(df)
    if raw_row_count is not None:
        dropped = raw_row_count - total_rows
        pct_dropped = (dropped / raw_row_count * 100) if raw_row_count > 0 else 0
        print(f"  Raw rows: {raw_row_count}")
        print(f"  Rows after processing: {total_rows}")
        print(f"  Rows dropped: {dropped} ({pct_dropped:.1f}%)")

    if total_rows == 0:
        print("  ⚠️ No rows remain - cannot report per-column nulls")
        return

    null_counts = df.isnull().sum()
    null_pct = (null_counts / total_rows * 100).round(1)

    # Overall missing-value rate across the entire dataset
    # (total nulls across all cells / total cells)
    total_cells = df.shape[0] * df.shape[1]
    total_nulls = null_counts.sum()
    overall_missing_pct = (total_nulls / total_cells * 100) if total_cells > 0 else 0

    print(f"  Overall missing values: {total_nulls} / {total_cells} cells "
          f"({overall_missing_pct:.2f}%)")

    report = pd.DataFrame({'missing_count': null_counts, 'missing_pct': null_pct})
    report = report[report['missing_count'] > 0]

    if len(report) == 0:
        print("  ✅ No missing values in any column")
    else:
        print(f"  Columns with missing values (% of that column):\n{report}")


def build_race_pace_dataset(session) -> pd.DataFrame:
    """
    Full pipeline: raw session -> model-ready DataFrame matching
    the schema expected by train_hybrid_predictor / fit_fp2_baseline_profile.

    Output columns:
        driver, lap, tyre_age, stint, compound, compound_encoded,
        actual_pace, track_temp, traffic_factor, is_sc_active
    """
    raw_row_count = len(session.laps)

    laps = clean_race_laps(session)

    if len(laps) == 0:
        return pd.DataFrame()

    laps = compute_sc_flag(laps)
    laps = attach_weather(laps, session)
    laps = compute_traffic_factor(laps)
    laps = encode_compound(laps)

    df = pd.DataFrame({
        'driver': laps['Driver'],
        'lap': laps['LapNumber'].astype(int),
        'tyre_age': laps['TyreLife'].astype(float),
        'stint': laps['Stint'].astype(int),
        'compound': laps['compound'],
        'compound_encoded': laps['compound_encoded'],
        'actual_pace': laps['lap_time_s'],
        'track_temp': laps['track_temp'],
        'traffic_factor': laps['traffic_factor'],
        'is_sc_active': laps['is_sc_active'],
    })

    # Final null check - drop any rows that still have gaps in critical fields
    df = df.dropna(subset=['actual_pace', 'tyre_age', 'track_temp'])
    df = df.reset_index(drop=True)

    report_missing_values(df, "Race Pace Dataset", raw_row_count)

    return df


def build_fp2_baseline_dataset(session, min_stint_laps: int = 5) -> pd.DataFrame:
    """
    Builds the clean FP2 long-run dataset used for fitting the
    deterministic degradation curve (fit_fp2_baseline_profile).

    fuel_corrected_pace is genuinely fuel-corrected here, using the
    stint-relative lap number 'i' as the fuel-load proxy - matching
    what the curve is fit against and what gets re-added at prediction
    time in modeling.py.
    """
    raw_row_count = len(session.laps)

    laps = clean_race_laps(session)

    if len(laps) == 0:
        return pd.DataFrame()

    laps = encode_compound(laps)
    laps = attach_weather(laps, session)

    FUEL_BURN_RATE = -0.055  # must match the constant used in modeling.py

    records = []
    for (driver, compound, stint), group in laps.groupby(['Driver', 'compound', 'Stint']):
        if len(group) < min_stint_laps:
            continue
        group = group.sort_values('LapNumber')
        for i, (_, lap) in enumerate(group.iterrows(), start=1):
            fuel_corrected_pace = lap['lap_time_s'] - (i * FUEL_BURN_RATE)
            records.append({
                'driver': driver,
                'compound': compound,
                'compound_encoded': lap['compound_encoded'],
                'stint': stint,
                'lap': i,  # stint-relative lap number, used as tyre-age proxy for curve fitting
                'fuel_corrected_pace': fuel_corrected_pace,
                'track_temp': lap['track_temp'],
            })

    df = pd.DataFrame(records)

    report_missing_values(df, "FP2 Baseline Dataset", raw_row_count)

    return df


def validate_dataset(df: pd.DataFrame, name: str = "dataset") -> bool:
    """
    Quick sanity checks before handing data to the modeling step.
    Prints a report; returns True if the dataset passes all checks.
    """
    print(f"\n--- Validating {name} ---")
    ok = True

    if len(df) == 0:
        print("  ❌ Dataset is empty")
        return False

    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"  ⚠️ Null values found:\n{null_counts[null_counts > 0]}")
        ok = False
    else:
        print("  ✅ No null values")

    if 'actual_pace' in df.columns:
        desc = df['actual_pace'].describe()
        print(f"  Lap time range: {desc['min']:.2f}s - {desc['max']:.2f}s "
              f"(mean {desc['mean']:.2f}s)")
        if desc['min'] < 30 or desc['max'] > 200:
            print("  ⚠️ Suspicious lap time range - check filtering")
            ok = False

    if 'stint' in df.columns and 'driver' in df.columns:
        stint_sizes = df.groupby(['driver', 'stint']).size()
        print(f"  Stint lap counts: min={stint_sizes.min()}, "
              f"max={stint_sizes.max()}, mean={stint_sizes.mean():.1f}")

    print(f"  Total rows: {len(df)}")
    print("  ✅ Validation passed" if ok else "  ⚠️ Validation flagged issues above")

    return ok


if __name__ == "__main__":
    import os
    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
    fastf1.Cache.enable_cache(cache_dir)

    session = fastf1.get_session(2023, 'Bahrain', 'R')
    session.load(telemetry=False, weather=True, messages=True)

    race_df = build_race_pace_dataset(session)
    validate_dataset(race_df, "2023 Bahrain Race")
    print(race_df.head())

    fp2_session = fastf1.get_session(2023, 'Bahrain', 'FP2')
    fp2_session.load(telemetry=False, weather=True, messages=False)

    fp2_df = build_fp2_baseline_dataset(fp2_session)
    validate_dataset(fp2_df, "2023 Bahrain FP2")
    print(fp2_df.head())