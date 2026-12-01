"""
Next Race (sketch page 3).

    "Next Race Name"   countdown                          [track map]
    ┌ Qualifying Results ┐ ┌ Predicted Outcome ┐ ┌ Weather Forecast ┐
    │ Pos Driver Q1-Q3   │ │ before/after quali│ ├ Current Standings┤
    └────────────────────┘ └───────────────────┘ └──────────────────┘
"""
import streamlit as st

import ui
from data import site_data as sd
from race_report import predictions_for, render_breakdown

tbl = ui.tables()
race = sd.current_event(tbl)

if race is None:
    st.title("Next Race")
    st.info("The season is over: there are no upcoming races in the calendar.")
    st.stop()


@st.cache_data(ttl="1h", show_spinner=False)
def weather(lat, lon, first, last):
    return sd.weather_forecast(lat, lon, first, last)


# Header: name + countdown | track map
title_col, map_col = st.columns([1.25, 1])
with title_col:
    st.caption(f"ROUND {race['round']} · {race['circuit'].upper()}, {race['place'].upper()}")
    st.title(race["name"])
    ui.countdown(race["start"])
    if race["phase"] != "upcoming":
        st.info(
            "This event stays here until its result is recorded. "
            "Any predictions below are forecasts made before the race."
        )
    sessions = [("Practice 1", race["fp1"]), ("Sprint", race["sprint"]),
                ("Qualifying", race["qualifying"]), ("Race", race["start"])]
    st.caption("  ·  ".join(f"**{name}** {when:%a %d %b, %H:%M}" for name, when in sessions if when is not None) + " (UTC)")
with map_col:
    map_slot = st.empty()

# Body: three columns
quali_col, pred_col, side_col = st.columns([1.25, 1.1, 1], gap="medium")

with quali_col, st.container(border=True):
    st.subheader("Qualifying :red[Results]")
    quali = sd.qualifying(tbl, race["id"])
    if quali.empty:
        st.info(sd.qualifying_message(race))
        st.caption("This table fills when qualifying results reach our downloaded dataset.")
    else:
        ui.show_table(quali, key="qualifying_results")

with pred_col, st.container(border=True):
    st.subheader("Predicted :red[Outcome]")
    pre_available = not sd.race_prediction(tbl, race, "pre").empty
    post_available = not sd.race_prediction(tbl, race, "post").empty
    after_quali = st.toggle(
        "After qualifying",
        value=post_available,
        disabled=not (pre_available and post_available),
        key=f"after_quali_{race['id']}_{pre_available}_{post_available}",
        help=(
            "Before: historical features only. "
            "After: historical features plus current qualifying results. "
            "Evo compares the post-qualifying prediction with the pre-qualifying prediction."
        ),
    )
    outcome = sd.predicted_outcome(tbl, race, after_quali)
    if outcome.empty:
        st.info(f"No prediction available for the {race['name']} yet.")
    else:
        st.caption(
            "Post-qualifying forecast · Evo compares it with the pre-qualifying order."
            if after_quali else "Pre-qualifying forecast · current qualifying results are not used."
        )
        ui.show_table(outcome, "Driver", key="prediction")
        if after_quali and not pre_available:
            st.caption("No pre-qualifying prediction is available for comparison.")

with side_col:
    with st.container(border=True):
        st.subheader("Weather :red[Forecast]")
        try:
            days = weather(race["lat"], race["lon"], *sd.weekend_days(race))
        except Exception:
            days = []
        if not days:
            st.caption("Weather data are unavailable for these dates.")
        for day in days:
            a, b = st.columns([1, 1.3])
            a.markdown(f"**{day['date']:%a %d}**  \n{day['sky']}")
            b.markdown(f"{day['max']:.0f}° / {day['min']:.0f}°C  \n💧 {day['rain']}% · 💨 {day['wind']:.0f} km/h")
        st.caption(f"Open-Meteo · {race['place']}")


# Use exactly the saved forecast shown by the existing prediction table.
# Feature breakdown belongs here, rather than in the removed standalone app.
if not outcome.empty:
    mode = 'post' if after_quali else 'pre'
    path = sd._prediction_file(race, mode)
    if path is not None:
        entry = dict(path=path, raceId=race['id'], mode=mode, source='Published forecast')
        try:
            render_breakdown(entry, predictions_for(entry), key=f"next_{race['id']}_{mode}")
        except Exception as error:
            st.caption(f'Prediction breakdown unavailable: {error}')

ui.draw_track_map(map_slot, tbl, race, height=380)
