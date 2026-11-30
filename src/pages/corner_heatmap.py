"""
Corner Heatmap: where on the track is qualifying time won and lost?

The analysis lives in visualizations/corner_heatmap_finished.py; this page
only adds the pickers and caching.
"""
import streamlit as st

import ui
from data import site_data as sd
from visualizations.corner_heatmap_finished import corner_heatmap_data, corner_heatmap_fig
from visualizations.track_map import TIF1_FIRST_YEAR, tif1_event_name

DEFAULT = (2026, "Mexico City Grand Prix")  # tight, dry qualifying: the clearest example


@st.cache_data(show_spinner=False)
def heatmap_data(year, event_name, driver):
    """Cached: the first load of a race downloads ~20 laps with tif1 (~20 s)."""
    return corner_heatmap_data(year, event_name, driver=driver)


@st.cache_data(show_spinner=False)
def event_names(year, rounds):
    """{round: tif1 event name} for the rounds that have results."""
    return {r: tif1_event_name(year, r) for r in rounds}


tbl = ui.tables()

st.title("Corner :red[Heatmap]")
st.caption("Where on the track is qualifying time won and lost? "
           "Each lap is compared, metre by metre, with the fastest lap of the session.")

# ── Pickers ──────────────────────────────────────────────────────────────────
with st.container(border=True):
    year_col, race_col, who_col = st.columns([1, 2, 2])
    seasons = [int(y) for y in sd.dd.seasons(tbl) if y >= TIF1_FIRST_YEAR]
    year = year_col.selectbox("Year", seasons, index=seasons.index(DEFAULT[0]) if DEFAULT[0] in seasons else 0,
                              key="heat_year")
    races = sd.races_with_results(tbl, year)                     # {round: "R19 · Mexican Grand Prix"}
    names = {r: n for r, n in event_names(year, tuple(races)).items() if n}
    rounds = list(names)
    default_round = next((r for r in rounds if names[r] == DEFAULT[1]), rounds[0] if rounds else None)
    if not rounds:
        st.info("No qualifying data for this season.")
        st.stop()
    rnd = race_col.selectbox("Race", rounds, index=rounds.index(default_round), format_func=races.get,
                             key=f"heat_race_{year}")
    event = names[rnd]
    who_slot = who_col.empty()  # filled once we know which drivers set a lap

# ── Data (field view first, so we know the drivers) ──────────────────────────
try:
    with st.spinner(f"Loading every qualifying lap of the {event} {year}… (first time ~20 s)"):
        field = heatmap_data(year, event, None)
except Exception as error:
    st.warning(f"No usable qualifying telemetry for this race ({error.__class__.__name__}).")
    st.stop()

options = ["Typical top-10 lap"] + field["drivers"]
choice = who_slot.selectbox("Compare", options, key=f"heat_who_{year}_{rnd}",
                            help="Typical top-10 lap = the median of the 10 fastest laps. "
                                 "Pick a driver to see where they lost time to the fastest lap.")
driver = None if choice == options[0] or choice == field["fastest"] else choice

data = field if driver is None else heatmap_data(year, event, driver)
if choice == field["fastest"]:
    st.info(f"{choice} set the fastest lap, the benchmark, so the field view is shown instead.")

# ── Chart ────────────────────────────────────────────────────────────────────
title = f"{event.replace(' Grand Prix', ' GP')} {year} · where qualifying time is won and lost"
st.plotly_chart(corner_heatmap_fig(data, title), width="stretch",
                config={"toImageButtonOptions": {"format": "png", "scale": 2, "filename": f"corner-heatmap-{year}-{rnd}"}})

# ── Key numbers ──────────────────────────────────────────────────────────────
corners = data["corners"]
worst, best = corners.loc[corners["loss"].idxmax()], corners.loc[corners["loss"].idxmin()]
a, b, c = st.columns(3)
a.metric("Most time lost", worst["corner"], f"{worst['loss']:+.3f} s", delta_color="inverse", border=True)
b.metric("Most time gained", best["corner"], f"{best['loss']:+.3f} s", delta_color="inverse", border=True)
c.metric("Whole lap", f"{corners['loss'].sum():+.3f} s", f"vs. {data['fastest']}", delta_color="off", border=True)

with st.expander("How this works"):
    st.markdown(f"""
1. **Laps:** every driver's fastest qualifying lap, from `tif1` telemetry. Only the
   10 fastest laps are compared (plus the driver you pick), so a lap in different
   track conditions doesn't distort the picture.
2. **Lining laps up:** each car's distance sensor drifts slightly, so every telemetry
   point is matched to the closest spot on the fastest lap ({data['fastest']}).
   Every lap then gets a time reading at the same markers, every 10 m.
3. **The heat:** how much longer the compared lap needs for each 10 m than the fastest
   lap, smoothed over ~200 m. Red/yellow = time lost, blue = time gained.
4. **Corners:** each corner owns the track from halfway after the previous corner to
   halfway before the next one, so braking zones and exits count too. The corner
   values add up to the real lap-time gap.

**Accuracy:** the telemetry has one sample every 20–30 m, so single corners are
accurate to roughly ±0.1 s. The overall pattern and the lap totals are reliable.
No model or AI involved: this is pure measurement.
""")
