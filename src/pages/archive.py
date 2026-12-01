"""Archive (sketch page 7): the full race report for any past race."""
import pandas as pd
import streamlit as st

import ui
from data import site_data as sd
from race_report import render_race_report

tbl = ui.tables()
latest = sd.previous_race(tbl)

title_col, pick_col = st.columns([2, 1.3], vertical_alignment="bottom")
title_col.title("Archive")
with pick_col, st.container(border=True):
    year_col, race_col = st.columns([1, 2])
    seasons = [int(y) for y in sd.dd.seasons(tbl)]
    season = year_col.selectbox("Year", seasons, key="archive_year")
    races = sd.races_with_results(tbl, season)  # {round: "R05 · Monaco Grand Prix"}
    rnd = race_col.selectbox("Race", list(races), format_func=races.get, key=f"archive_race_{season}")

race = sd.race_info(tbl, sd.race_id_for(tbl, season, rnd))
race_details = tbl["races"].loc[
    tbl["races"]["id"].eq(race["id"])
].iloc[0]

name_col, map_col = st.columns([1.25, 1], gap="large")
with name_col:
    st.caption(
        f"ROUND {race['round']} · "
        f"{race['circuit'].upper()}, {race['place'].upper()}"
    )
    st.title(race["name"])
    if pd.notna(race_details["time"]):
        st.caption(f"{race['start']:%a %d %b %Y · %H:%M} UTC")
    else:
        st.caption(f"{race['date']:%a %d %b %Y}")

    length_col, corners_col, laps_col = st.columns(3)
    length = race_details["courseLength"]
    corners = race_details["turns"]
    laps = race_details["laps"]
    length_col.metric("Circuit length", f"{length:.3f} km" if pd.notna(length) else "—")
    corners_col.metric("Corners", str(int(corners)) if pd.notna(corners) else "—")
    laps_col.metric("Completed laps", str(int(laps)) if pd.notna(laps) else "—")

with map_col:
    map_slot = st.empty()

render_race_report(tbl, season, rnd, archive=True, key="arch_")

# fill the header map after the report is visible
ui.draw_track_map(
    map_slot, tbl, race, height=380,
    before_race_id=race["id"], show_corners=True,
)
