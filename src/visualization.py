import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import fastf1

from src.processing import build_race_pace_dataset

# Cache setup
cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
fastf1.Cache.enable_cache(cache_dir)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

COMPOUND_COLORS = {
    'SOFT': '#DA291C',
    'MEDIUM': '#FFD700',
    'HARD': '#F0F0F0',
    'INTERMEDIATE': '#43B02A',
    'WET': '#0067AD',
    'UNKNOWN': '#888888',
}

YEARS = [2022, 2023, 2024]
DRIVER_CODE = 'HAM'
EVENT = 'Silverstone'


def load_hamilton_silverstone(year: int) -> pd.DataFrame:
    """Loads and processes Silverstone race data, filtered to Hamilton."""
    session = fastf1.get_session(year, EVENT, 'R')
    session.load(telemetry=False, weather=True, messages=True)

    df = build_race_pace_dataset(session)
    df = df[df['driver'] == DRIVER_CODE].reset_index(drop=True)
    df['year'] = year
    return df


def plot_degradation_curves_by_year(dfs: dict, save_as: str):
    """
    Lap time vs tyre age for Hamilton, one subplot per year,
    colored by compound with a quadratic fit line.
    """
    fig, axes = plt.subplots(1, len(dfs), figsize=(6 * len(dfs), 6), sharey=True)
    if len(dfs) == 1:
        axes = [axes]

    for ax, (year, df) in zip(axes, dfs.items()):
        if len(df) == 0:
            ax.set_title(f"{year} - No Data")
            continue

        for compound in df['compound'].unique():
            subset = df[df['compound'] == compound]
            if len(subset) < 3:
                continue
            color = COMPOUND_COLORS.get(compound, '#888888')
            ax.scatter(subset['tyre_age'], subset['actual_pace'],
                       alpha=0.5, s=30, color=color, label=compound, edgecolors='black', linewidths=0.3)

            if len(subset) >= 5:
                coeffs = np.polyfit(subset['tyre_age'], subset['actual_pace'], 2)
                x_fit = np.linspace(subset['tyre_age'].min(), subset['tyre_age'].max(), 100)
                y_fit = np.polyval(coeffs, x_fit)
                ax.plot(x_fit, y_fit, color=color, linewidth=2.5)

        ax.set_title(f"Silverstone {year}", fontsize=13)
        ax.set_xlabel('Tyre Age (laps)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(title='Compound', fontsize=9)

    axes[0].set_ylabel('Lap Time (seconds)', fontsize=10)
    fig.suptitle(f'{DRIVER_CODE} - Degradation Curves at Silverstone (2022-2024)', fontsize=15)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_stint_pace_evolution_by_year(dfs: dict, save_as: str):
    """
    Lap number vs lap time for Hamilton, one subplot per year,
    colored by stint, with SC laps highlighted.
    """
    fig, axes = plt.subplots(1, len(dfs), figsize=(6 * len(dfs), 6), sharey=True)
    if len(dfs) == 1:
        axes = [axes]

    stint_colors = plt.cm.tab10.colors

    for ax, (year, df) in zip(axes, dfs.items()):
        if len(df) == 0:
            ax.set_title(f"{year} - No Data")
            continue

        for i, (stint, group) in enumerate(df.groupby('stint')):
            group = group.sort_values('lap')
            ax.plot(group['lap'], group['actual_pace'], 'o-',
                    color=stint_colors[i % len(stint_colors)],
                    label=f'Stint {int(stint)}', markersize=4)

        sc_laps = df[df['is_sc_active'] == 1]
        if len(sc_laps) > 0:
            for lap in sc_laps['lap']:
                ax.axvspan(lap - 0.5, lap + 0.5, color='yellow', alpha=0.2)

        ax.set_title(f"Silverstone {year}", fontsize=13)
        ax.set_xlabel('Lap Number', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Lap Time (seconds)', fontsize=10)
    fig.suptitle(f'{DRIVER_CODE} - Stint Pace Evolution at Silverstone (2022-2024)\n(yellow = Safety Car laps)', fontsize=14)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")


def plot_compound_comparison_by_year(dfs: dict, save_as: str):
    """
    Box plot of lap time distribution by compound, one panel per year.
    """
    fig, axes = plt.subplots(1, len(dfs), figsize=(6 * len(dfs), 6), sharey=True)
    if len(dfs) == 1:
        axes = [axes]

    for ax, (year, df) in zip(axes, dfs.items()):
        if len(df) == 0:
            ax.set_title(f"{year} - No Data")
            continue

        compounds_present = [c for c in ['SOFT', 'MEDIUM', 'HARD'] if c in df['compound'].unique()]
        data = [df[df['compound'] == c]['actual_pace'].values for c in compounds_present]
        colors = [COMPOUND_COLORS.get(c, '#888888') for c in compounds_present]

        bp = ax.boxplot(data, tick_labels=compounds_present, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(f"Silverstone {year}", fontsize=13)
        ax.set_xlabel('Compound', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    axes[0].set_ylabel('Lap Time (seconds)', fontsize=10)
    fig.suptitle(f'{DRIVER_CODE} - Compound Pace Comparison at Silverstone (2022-2024)', fontsize=15)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, save_as)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    print("Loading Hamilton Silverstone data across 2022-2024...")
    dfs = {}
    for year in YEARS:
        print(f"  Loading {year}...")
        dfs[year] = load_hamilton_silverstone(year)
        print(f"    {len(dfs[year])} laps loaded")

    print("\nGenerating plots...")
    plot_degradation_curves_by_year(dfs, "hamilton_silverstone_degradation.png")
    plot_stint_pace_evolution_by_year(dfs, "hamilton_silverstone_stints.png")
    plot_compound_comparison_by_year(dfs, "hamilton_silverstone_compounds.png")

    print("\nDone. Check the outputs/ folder.")