# F1 Live Race Pace Forecaster under Degradation

A race-pace forecasting pipeline for Formula 1, built on real session data from the FastF1 API. The model predicts a driver's lap times within a stint using a race-local degradation trend, with stint-boundary awareness so forecasts don't extrapolate across pit stops and tyre changes.

## Repository Structure

    f1-pace-forecaster/
    │
    ├── data/
    │   └── cache/                  # FastF1 cache (not tracked in git - regenerate locally)
    │
    ├── src/
    │   ├── __init__.py
    │   ├── ingestion.py             # Pulls and caches raw session data from FastF1
    │   ├── processing.py            # Cleans laps, computes traffic factor, SC flags, weather
    │   ├── modeling.py               # Race-local trend fitting, rolling forecast, evaluation
    │   ├── plotting.py                # Chart generation
    │   ├── generalization.py          # Multi-driver, multi-race evaluation across a season
    │   └── track_analysis.py           # Correlates track degradation metrics with model performance
    │
    ├── outputs/                    # Generated plots and result CSVs
    ├── f1_forecaster.py             # Main entrypoint
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Setup

    python -m venv venv
    venv\Scripts\activate          # Windows
    # source venv/bin/activate     # macOS/Linux

    pip install -r requirements.txt

## Usage

Single race, single driver, rolling forecast:

    python f1_forecaster.py --year 2023 --event Silverstone --driver HAM --window 10

Arguments:
- `--year` — season year (default: 2023)
- `--event` — race name (default: Silverstone)
- `--driver` — 3-letter driver code, e.g. `HAM`, `VER`. Omit for all drivers.
- `--window` — how many laps ahead to forecast at each rolling step (default: 10)
- `--no-plot` — skip plot generation

Multi-race generalization study across a full season:

    python -m src.generalization

Track-level correlation analysis (run after the generalization study):

    python -m src.track_analysis

## Methodology

**Data pipeline.** Race session data is pulled via FastF1. Laps are cleaned by removing in/out-laps, statistical outliers (laps more than 107% of a driver's median pace), and laps with missing timing data. Safety Car periods are flagged from track status codes, track temperature is matched to each lap from weather data by session-elapsed time, and a traffic factor (gap to the car ahead) is derived from timing data.

**Forecasting model.** For a given driver, at every lap `t`, a linear trend (`pace = a * tyre_age + b`) is fit using only the laps observed so far in that race — no separate practice-session data is used. That trend is then used to forecast the next N laps. The forecast stops at the boundary of the current tyre stint: if a pit stop falls within the forecast window, predictions are not extended into the new stint, since tyre age resets and the compound may change.

This rolling approach is re-run at every lap across the race, producing predictions at every forecast horizon (1 lap ahead, 2 laps ahead, and so on), which are evaluated in aggregate.

**Evaluation.** MAE and MAPE-based accuracy are used as the primary metrics rather than R², since lap times are a naturally low-variance series and R² is unstable on this kind of data. The full pipeline was run across every driver and every race in a season to test whether results held beyond a single race, and a separate analysis tested whether track-level degradation severity explains variation in model performance across circuits.

## Future Improvements

- Compound-aware degradation slopes, modeled separately per tyre compound rather than one linear fit per stint
- Explicit modeling of the Safety Car tyre-cooling reset effect, rather than excluding those laps from evaluation
- Probabilistic forecasts with prediction intervals instead of point estimates
- Cross-season validation across multiple years within the same regulation era
- A traffic factor derived from telemetry-based position data instead of timing-gap approximation
