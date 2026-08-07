import os
import time
import fastf1

# 1. Setup cache path
cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
os.makedirs(cache_dir, exist_ok=True)
fastf1.Cache.enable_cache(cache_dir)

years = [2023]

for year in years:
    print(f"--- Processing season: {year} ---")
    schedule = fastf1.get_event_schedule(year)

    for round_number in schedule['RoundNumber']:
        if round_number == 0:
            continue  # skip pre-season testing

        try:
            session = fastf1.get_session(year, round_number, 'R')
            print(f"Loading {session.event['EventName']}...")
            session.load(telemetry=True, weather=True, messages=True)
            print(f"Successfully loaded: {session.event['EventName']} {year}")
            time.sleep(1)

        except Exception as e:
            print(f"Could not load session for round {round_number} of {year}: {e}")

print("Data ingestion complete.")