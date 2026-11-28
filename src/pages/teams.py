"""
Constructor Standings (sketch page 5). Same layout as the Driver Standings
page; the selectors and points chart are the team's work.
"""
import streamlit as st

import ui
from data import dashboard_data as dd
from data import site_data as sd
from visualizations import championship_charts as cc

tables = ui.tables()

title_col, forecast_col = st.columns([4, 1], vertical_alignment="bottom")
title_col.title("Constructor Standings")

# use the latest available season and completed standings round
season = int(dd.seasons(tables)[0])

season_standings = tables["team_standings"].loc[
    tables["team_standings"]["year"].eq(season)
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

season_end = int(calendar["round"].max())
forecast = forecast_col.toggle("Forecast", key=f"teams_forecast_{season}_{selected_round}", disabled=selected_round >= season_end,
                               help="Show the championship model's projected final standings")

if (fav := sd.favorite_team(tables, season, selected_round)):
    ui.banner(*fav)

# ── Body ─────────────────────────────────────────────────────────────────────
table_col, charts_col = st.columns([1, 1], gap="medium")

with table_col:
    ui.standings_card(
        tables, season, selected_round, "team",
        key="teams_",
        forecast=forecast,
        show_evo=forecast,
    )

with charts_col:
    with st.container(border=True):
        cc.render_points_evolution(tables, season, selected_round, "team",
                                   title="Constructor Points Evolution", forecast=forecast)
    if selected_round < season_end:
        with st.container(border=True):
            st.subheader("Simulated Final Points :blue[All]")
            cc.render_constructor_final_points(tables, season, selected_round)
