import tif1
import numpy as np
import pandas as pd

def times_on_grid(laps, steps = 10):
    np.arange(0, 4, step)



def load_fastest_laps(year, event_name ):
    session = tif1.get_session(year, event_name, 'Qualifying')
    
    laps = {}

    for driver in session.drivers_df["Driver"]:
        try:
            tel = session.get_driver(driver).get_fastest_lap_tel()
        except Exception:
            continue
        tel = tel[["Distance", "Time", "X", "Y"]]
        tel["Time"] = tel["Time"].dt.total_seconds()
        laps[driver] = tel
    return laps


if __name__ == "__main__":
    laps = load_fastest_laps(2026, "São Paulo Grand Prix")
    print(len(laps), "drivers")
    print(laps["NOR"].head())
