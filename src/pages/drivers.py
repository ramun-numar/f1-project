"""
Driver Standings (sketch page 4).

    Driver Standings                                    [Forecast 👁 synced]
    [ Winner / Favorite ]
    ┌ Driver Standings ┐  ┌ Driver Points Evolution (team's chart) ┐
    │ Pos Driver Pts Evo│  ├ Simulated Final Points Top 5 (team's) ┤
    └──────────────────┘  └────────────────────────────────────────┘

The season / "after race" selectors and both charts are the team's work;
the charts now live in visualizations/championship_charts.py so other pages
can reuse them.
"""
import streamlit as st

import ui
from data import dashboard_data as dd
from data import site_data as sd
from visualizations import championship_charts as cc

tables = ui.tables()

title_col, forecast_col = st.columns([4, 1], vertical_alignment="bottom")
title_col.title("Driver Standings")

# use the latest available season and completed standings round
season = int(dd.seasons(tables)[0])

season_standings = tables["driver_standings"].loc[
    tables["driver_standings"]["year"].eq(season)
]

selected_round = int(min(
    dd.last_round(tables, season),
    season_standings["round"].max(),
))

calendar = tables["races"].loc[
    tables["races"]["year"].eq(season)
].sort_values("round")

race = calendar.loc[calendar["round"].eq(selected_round)].iloc[0]
race_name = tables["grands_prix"].get(
    race["grandPrixId"], race["officialName"]
)

st.caption(f"{season} · After round {selected_round} · {race_name}")

# One toggle drives both the table and the chart ("synced" in the sketch).
season_end = int(calendar["round"].max())
forecast = forecast_col.toggle("Forecast", key=f"drivers_forecast_{season}_{selected_round}", disabled=selected_round >= season_end,
                               help="Show the championship model's projected final standings")

ui.banner(*sd.favorite(tables, season, selected_round))

# ── Body ─────────────────────────────────────────────────────────────────────
table_col, charts_col = st.columns([1, 1], gap="medium")

with table_col:
    ui.standings_card(
        tables, season, selected_round, "driver",
        key="drivers_",
        forecast=forecast,
        show_evo=forecast,
    )

with charts_col:
    with st.container(border=True):
        cc.render_points_evolution(tables, season, selected_round, "driver",
                                   title="Driver Points Evolution", forecast=forecast)
    if selected_round < season_end:
        with st.container(border=True):
            st.subheader("Simulated Final Points :blue[Top 5]")
            cc.render_simulated_points(tables, season, selected_round)
