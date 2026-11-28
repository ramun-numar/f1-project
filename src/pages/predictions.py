"""
Championship Predictions (sketch page 6).

    ┌ Title Probabilities ┐
    │ Driver | Const.     │
    ├ Evolution of drivers' title probability ─────────┤   (team's chart)
    ├ Evolution of constructors' title probability ────┤   (team's chart)

The season / "forecast after" selectors and both charts are the team's work.
Their simulated-points chart moved to the Driver Standings page (sketch 4),
and the race prediction explorer (src/app.py) now has its own page,
pages/race_explorer.py.
"""
import pandas as pd
import streamlit as st
from visualizations.market_comparison import render_market_comparison

import ui
from data import dashboard_data as dd
from visualizations import championship_charts as cc

st.title("Championship :red[Predictions]")

tables = ui.tables()

# ── Selectors (team code) ────────────────────────────────────────────────────
# show the latest forecast for the current standings season
season = int(dd.seasons(tables)[0])
latest_round = dd.last_round(tables, season)

timeline = pd.DataFrame(dd.championship_timeline(tables, season))

# exclude forecasts beyond the latest recorded results
if not timeline.empty:
    timeline = timeline.loc[timeline["round"].le(latest_round)]

if timeline.empty:
    st.info(f"No championship forecast saved for the current season ({season}) yet.")
    st.stop()

selected_round = int(timeline["round"].max())

race = tables["races"].loc[
    tables["races"]["year"].eq(season)
    & tables["races"]["round"].eq(selected_round)
].iloc[0]

race_name = tables["grands_prix"].get(
    race["grandPrixId"], race["officialName"]
)

st.caption(
    f"{season} · Latest forecast · After round {selected_round} · {race_name}"
)

# ── Body ─────────────────────────────────────────────────────────────────────
probs_col, _ = st.columns([1, 1])
with probs_col:
    ui.title_probability_card(tables, season, selected_round)

render_market_comparison(timeline, season, selected_round)

with st.container(border=True):
    st.subheader("Evolution of Drivers' :red[Title Probability]")
    cc.render_driver_title_probability(tables, season, selected_round)

with st.container(border=True):
    st.subheader("Evolution of Constructors' :red[Title Probability]")
    cc.render_constructor_title_probability(tables, season, selected_round)


# hide point forecasts once the season is complete
final_round = int(
    tables["races"].loc[
        tables["races"]["year"].eq(season), "round"
    ].max()
)

if latest_round < final_round:
    with st.container(border=True):
        st.subheader("Predicted Final Points")

        drivers_tab, constructors_tab = st.tabs([
            "Drivers · Top 5",
            "Constructors",
        ])

        with drivers_tab:
            cc.render_simulated_points(tables, season, selected_round)

        with constructors_tab:
            cc.render_constructor_final_points(
                tables, season, selected_round
            )