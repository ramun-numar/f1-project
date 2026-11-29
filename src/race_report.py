"""
The race report shared by the Previous Race and Archive pages.

Both sketches show the same core: standings after the race, the overtake
(position) plot, telemetry and the model's error. The Archive adds the
points-evolution plot and the championship simulations (archive=True).
"""
import streamlit as st

import ui
from data import site_data as sd
from visualizations import championship_charts as cc


@st.cache_data(show_spinner=False)
def _position_plot(year, event_name, race_id=None):
    from visualizations.visualizations import plot_position_development
    return plot_position_development(year, event_name, race_id=race_id)


@st.cache_data(show_spinner=False)
def _top_two(year, event_name):
    import tif1
    results = tif1.get_session(year, event_name, "Race").results.sort_values("Position")
    return results["Abbreviation"].head(2).tolist(), results["LastName"].head(2).tolist()


def _telemetry(year, event_name, key):
    """Team's fastest-lap telemetry animation, winner vs. P2 (loaded on demand)."""
    if not st.toggle("Fastest-lap telemetry: winner vs. P2", key=f"tel_{key}"):
        st.caption("Turn on to load the animated telemetry comparison (takes a while).")
        return
    from visualizations.telemetry_animation import telemetry_viz_2drivers_2modes
    try:
        with st.spinner("Loading telemetry…"):
            (d1, d2), names = _top_two(year, event_name)
            st.caption(f"{names[0]} vs. {names[1]}")
            st.plotly_chart(telemetry_viz_2drivers_2modes(year, event_name, d1, d2), width="stretch")
    except Exception as error:
        st.warning(f"Telemetry unavailable for this race ({error.__class__.__name__}).")


def render_race_report(tbl, season, rnd, archive=False, key=""):
    from visualizations.track_map import tif1_event_name, TIF1_FIRST_YEAR

    race = sd.race_info(tbl, sd.race_id_for(tbl, season, rnd))

    with st.container(border=True):
        st.subheader("Race :red[Result]")
        ui.show_race_results(sd.race_result_table(tbl, race["id"]))

    has_tif1 = season >= TIF1_FIRST_YEAR
    final_round = int(tbl["races"].loc[tbl["races"]["year"].eq(season), "round"].max())
    labels = ["Standings", "Position Changes", "Telemetry"]
    if archive:
        labels.append("Points Evolution")
        if rnd < final_round:
            labels.append("Simulations")
    labels.append("Model Discussion")

    # execute only the selected section so hidden charts do not download data
    tabs = dict(zip(labels, st.tabs(
        labels, key=f"{key}report_{season}_{rnd}", on_change="rerun"
    )))

    if tabs["Standings"].open:
        with tabs["Standings"]:
            drivers_col, teams_col = st.columns(2, gap="medium")
            with drivers_col:
                st.subheader("Driver :red[Standings]")
                ui.show_table(sd.standings_table(tbl, season, rnd, "driver"), "Driver", key=f"{key}d")
            with teams_col:
                st.subheader("Constructor :red[Standings]")
                teams = sd.standings_table(tbl, season, rnd, "team")
                if teams.empty:
                    st.info("No constructors' championship this season.")
                else:
                    ui.show_table(teams, "Constructor", key=f"{key}t")

    if tabs["Position Changes"].open:
        with tabs["Position Changes"]:
            st.subheader("Race :red[Position Changes]")
            st.caption(
                "Lap-by-lap positions. Changes can include pit stops and retirements, "
                "so they do not all represent on-track overtakes. "
                "Team colors match the selected season. Each team's higher-classified driver "
                "has a solid line; teammates have dashed lines."
            )
            if not has_tif1:
                st.info("Lap-by-lap positions are only available from 2018.")
            else:
                try:
                    with st.spinner("Loading lap positions…"):
                        event_name = tif1_event_name(season, rnd)
                        if event_name is None:
                            st.info("Position data are unavailable for this event.")
                        else:
                            st.plotly_chart(
                                _position_plot(season, event_name, race["id"]), width="stretch",
                                config={"displayModeBar": False}, key=f"{key}pos",
                            )
                except Exception as error:
                    st.caption(f"Position data unavailable ({error.__class__.__name__}).")

    if tabs["Telemetry"].open:
        with tabs["Telemetry"]:
            st.subheader("Race :red[Telemetry]")
            if not has_tif1:
                st.info("Telemetry data are only available from 2018.")
            else:
                try:
                    event_name = tif1_event_name(season, rnd)
                    if event_name is None:
                        st.info("Telemetry is unavailable for this event.")
                    else:
                        _telemetry(season, event_name, f"{key}{season}_{rnd}")
                except Exception as error:
                    st.caption(f"Telemetry unavailable ({error.__class__.__name__}).")

    if archive and tabs["Points Evolution"].open:
        with tabs["Points Evolution"]:
            cc.render_points_evolution(
                tbl, season, rnd, "driver", title="Driver Points Evolution", key=f"{key}arch_"
            )

    if "Simulations" in tabs and tabs["Simulations"].open:
        with tabs["Simulations"]:
            ui.title_probability_card(tbl, season, rnd)
            st.subheader("Simulated Final Points · Top 5")
            cc.render_simulated_points(tbl, season, rnd)

    if tabs["Model Discussion"].open:
        with tabs["Model Discussion"]:
            ui.model_error_card(tbl, race)
