"""Previous Race (sketch page 2): the report for the latest race with results."""
import pandas as pd
import streamlit as st

import ui
from data import site_data as sd
from race_report import render_race_report

tbl = ui.tables()
race = sd.previous_race(tbl)

race_details = tbl["races"].loc[
    tbl["races"]["id"].eq(race["id"])
].iloc[0]

title_col, map_col = st.columns([1.25, 1], gap="large")
with title_col:
    st.caption(
        f"LAST RECORDED RACE · ROUND {race['round']} · "
        f"{race['circuit'].upper()}, {race['place'].upper()}"
    )
    st.title(race["name"])
    st.caption(f"{race['start']:%a %d %b %Y · %H:%M} UTC")

    length_col, corners_col, laps_col = st.columns(3)
    length = race_details["courseLength"]
    corners = race_details["turns"]
    laps = race_details["laps"]
    length_col.metric("Circuit length", f"{length:.3f} km" if pd.notna(length) else "—")
    corners_col.metric("Corners", str(int(corners)) if pd.notna(corners) else "—")
    laps_col.metric("Completed laps", str(int(laps)) if pd.notna(laps) else "—")

    current = sd.current_event(tbl)
    if current is not None and current["phase"] != "upcoming":
        st.info(
            f"{current['name']} results are not recorded yet. "
            "Showing the latest available race result."
        )

with map_col:
    map_slot = st.empty()

render_race_report(tbl, race["year"], race["round"], key="prev_")

# fill the header map after the report is visible
ui.draw_track_map(
    map_slot, tbl, race, height=380,
    before_race_id=race["id"], show_corners=True,
)
