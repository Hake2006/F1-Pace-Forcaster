import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_forecast_comparison(race_df: pd.DataFrame, forecast_df: pd.DataFrame,
                              horizon_origin: int, title: str, save_as: str):
    """
    Plots actual observed pace, the deterministic baseline curve,
    and the ML-hybrid forecast, with the forecast horizon and any
    Safety Car laps marked.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(race_df['lap'], race_df['actual_pace'], 'o-',
            color='#1f77b4', label='Actual Observed Pace', markersize=5, linewidth=1.5)

    ax.plot(race_df['lap'], race_df['base_profile_pred'], '--',
            color='#7f7f7f', label='Deterministic Baseline (FP2 curve)', linewidth=2)

    if len(forecast_df) > 0:
        ax.plot(forecast_df['lap'], forecast_df['forecast_pace'], 's--',
                color='#d62728', label='Hybrid ML Forecast', markersize=5, linewidth=2)

    ax.axvline(x=horizon_origin, color='#80858c', linestyle=':', linewidth=2,
               label='Forecast Horizon')

    sc_laps = race_df[race_df['is_sc_active'] == 1]['lap']
    if len(sc_laps) > 0:
        ax.axvspan(sc_laps.min() - 0.5, sc_laps.max() + 0.5,
                   color='#fcbd00', alpha=0.15, label='Safety Car Period')

    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Lap Number', fontsize=11)
    ax.set_ylabel('Lap Time (seconds)', fontsize=11)
    ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_rolling_forecast_accuracy(eval_df: pd.DataFrame, title: str, save_as: str):
    """
    Plots how forecast error (MAE) grows as a function of how many
    laps ahead the prediction was made - the core diagnostic for a
    rolling forecast setup.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(eval_df['laps_ahead'], eval_df['mae'], 'o-', color='#d62728', label='MAE (seconds)')
    ax1.set_xlabel('Laps Ahead', fontsize=11)
    ax1.set_ylabel('MAE (seconds)', fontsize=11, color='#d62728')
    ax1.tick_params(axis='y', labelcolor='#d62728')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(eval_df['laps_ahead'], eval_df['r2'], 's--', color='#1f77b4', label='R²')
    ax2.set_ylabel('R²', fontsize=11, color='#1f77b4')
    ax2.tick_params(axis='y', labelcolor='#1f77b4')

    ax1.set_title(title, fontsize=14)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_mae_vs_horizon(eval_df: pd.DataFrame, title: str, save_as: str):
    """
    Clean line plot showing forecast accuracy decay as a function of
    how many laps ahead the prediction was made. Uses MAE (seconds)
    on the primary axis and Accuracy% on a secondary axis, since MAE
    is the more physically meaningful metric and Accuracy% is the
    more intuitive one for a general audience.

    eval_df must have columns: laps_ahead, mae, accuracy_pct
    (this is exactly what evaluate_rolling_forecast returns)
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color_mae = '#d62728'
    ax1.plot(eval_df['laps_ahead'], eval_df['mae'], 'o-',
              color=color_mae, linewidth=2.5, markersize=7, label='MAE (seconds)')
    ax1.set_xlabel('Laps Ahead', fontsize=12)
    ax1.set_ylabel('Mean Absolute Error (seconds)', fontsize=12, color=color_mae)
    ax1.tick_params(axis='y', labelcolor=color_mae)
    ax1.set_xticks(eval_df['laps_ahead'])
    ax1.grid(True, alpha=0.3)

    color_acc = '#1f77b4'
    ax2 = ax1.twinx()
    ax2.plot(eval_df['laps_ahead'], eval_df['accuracy_pct'], 's--',
              color=color_acc, linewidth=2, markersize=6, alpha=0.8, label='Accuracy (%)')
    ax2.set_ylabel('Accuracy (%)', fontsize=12, color=color_acc)
    ax2.tick_params(axis='y', labelcolor=color_acc)
    ax2.set_ylim(min(95, eval_df['accuracy_pct'].min() - 1), 100.5)

    ax1.set_title(title, fontsize=14)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=True,
               facecolor='white', framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_results_dashboard(eval_df: pd.DataFrame, track_summary_df: pd.DataFrame,
                             correlation_df: pd.DataFrame, title: str, save_as: str):
    """
    Multi-panel results dashboard consolidating the key findings:
      1. MAE vs laps ahead (accuracy decay)
      2. MAE by track, sorted (shows range of difficulty across circuits)
      3. lap_time_std vs mae_mean scatter with trend line (the strongest
         significant correlation found)
      4. R² by track, sorted (shows R² instability despite good MAE)

    eval_df: output of evaluate_rolling_forecast (laps_ahead, mae, accuracy_pct, ...)
    track_summary_df: output of summarize_by_track (event, mae_mean, r2_mean, ...)
    correlation_df: merged output from track_analysis.py
        (must have lap_time_std, mae_mean columns)
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: MAE vs laps ahead
    ax = axes[0, 0]
    ax.plot(eval_df['laps_ahead'], eval_df['mae'], 'o-', color='#d62728',
             linewidth=2.5, markersize=7)
    ax.set_xlabel('Laps Ahead', fontsize=11)
    ax.set_ylabel('MAE (seconds)', fontsize=11)
    ax.set_title('Forecast Accuracy vs Horizon', fontsize=13)
    ax.set_xticks(eval_df['laps_ahead'])
    ax.grid(True, alpha=0.3)

    # Panel 2: MAE by track, sorted
    ax = axes[0, 1]
    sorted_tracks = track_summary_df.sort_values('mae_mean')
    short_names = sorted_tracks['event'].str.replace(' Grand Prix', '', regex=False)
    ax.barh(short_names, sorted_tracks['mae_mean'], color='#ff7f0e', alpha=0.85)
    ax.set_xlabel('Mean MAE (seconds)', fontsize=11)
    ax.set_title('MAE by Track (1 lap ahead)', fontsize=13)
    ax.grid(True, alpha=0.3, axis='x')

    # Panel 3: lap_time_std vs MAE scatter with trend line
    ax = axes[1, 0]
    if 'lap_time_std' in correlation_df.columns and 'mae_mean' in correlation_df.columns:
        x = correlation_df['lap_time_std']
        y = correlation_df['mae_mean']
        ax.scatter(x, y, color='#2ca02c', s=60, alpha=0.75, edgecolors='black', linewidths=0.5)

        valid = correlation_df[['lap_time_std', 'mae_mean']].dropna()
        if len(valid) >= 2:
            coeffs = np.polyfit(valid['lap_time_std'], valid['mae_mean'], 1)
            x_line = np.linspace(valid['lap_time_std'].min(), valid['lap_time_std'].max(), 100)
            y_line = np.polyval(coeffs, x_line)
            ax.plot(x_line, y_line, '--', color='#2ca02c', linewidth=2, alpha=0.8)

        ax.set_xlabel('Track Lap-Time Std Dev (seconds)', fontsize=11)
        ax.set_ylabel('Mean MAE (seconds)', fontsize=11)
        ax.set_title('MAE vs Track Lap-Time Variance', fontsize=13)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Correlation data not available', ha='center', va='center')
        ax.set_title('MAE vs Track Lap-Time Variance', fontsize=13)

    # Panel 4: R² by track, sorted
    ax = axes[1, 1]
    sorted_tracks_r2 = track_summary_df.sort_values('r2_mean')
    short_names_r2 = sorted_tracks_r2['event'].str.replace(' Grand Prix', '', regex=False)
    colors = ['#d62728' if v < 0 else '#2ca02c' for v in sorted_tracks_r2['r2_mean']]
    ax.barh(short_names_r2, sorted_tracks_r2['r2_mean'], color=colors, alpha=0.85)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('Mean R²', fontsize=11)
    ax.set_title('R² by Track (1 lap ahead)', fontsize=13)
    ax.grid(True, alpha=0.3, axis='x')

    fig.suptitle(title, fontsize=16, y=1.00)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

if __name__ == "__main__":
    from src.modeling import run_rolling_forecast, evaluate_rolling_forecast
    from src.processing import build_race_pace_dataset
    import fastf1
    import pandas as pd
    import os

    cache_dir = os.path.join('data', 'cache')
    fastf1.Cache.enable_cache(cache_dir)

    # Single-race MAE-vs-horizon plot (e.g. HAM Silverstone)
    session = fastf1.get_session(2023, 'Silverstone', 'R')
    session.load(telemetry=False, weather=True, messages=True)
    race_df = build_race_pace_dataset(session)
    race_df = race_df[race_df['driver'] == 'HAM']

    rolling_df = run_rolling_forecast(race_df, forecast_window=10)
    eval_df = evaluate_rolling_forecast(rolling_df)

    plot_mae_vs_horizon(
        eval_df,
        title="HAM - Silverstone 2023: Forecast Accuracy vs Horizon",
        save_as="mae_vs_horizon_ham_silverstone.png"
    )

    # Dashboard using your saved generalization/correlation results
    track_summary = pd.read_csv('outputs/summary_by_track.csv')
    correlation_data = pd.read_csv('outputs/track_metrics_correlation.csv')

    plot_results_dashboard(
        eval_df, track_summary, correlation_data,
        title="F1 Race Pace Forecaster: Results Summary (2023 Season)",
        save_as="results_dashboard_2023.png"
    )