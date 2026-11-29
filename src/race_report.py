"""Shared race analysis for Previous Race and Archive, including UI helpers."""
from pathlib import Path

import pandas as pd
import streamlit as st

import ui
from data import dashboard_data as dd
from data import site_data as sd
from visualizations import championship_charts as cc
from visualizations import visualizations as ct
from visualizations.theme import team_logo


@st.cache_data(show_spinner=False)
def _catalog(project_dir, versions):
    return ct.load_prediction_catalog(project_dir)


def prediction_catalog():
    root = Path(dd.PROJECT_DIR)
    base = root / 'data/predictions'
    files = [root / 'data/evaluation/race_backtest_predictions.csv']
    for pattern in ('[0-9][0-9][0-9][0-9]/*/*/metadata.json',
                    '[0-9][0-9][0-9][0-9]/*/*/*/metadata.json'):
        for meta in base.glob(pattern):
            files.extend([meta, meta.parent / 'prediction.csv'])
    versions = tuple((str(p), p.stat().st_mtime_ns) for p in sorted(set(files)) if p.is_file())
    return _catalog(str(root), versions)


@st.cache_data(show_spinner=False)
def _read_predictions(path, race_id, mode, source, modified):
    return ct.load_race_predictions(dict(path=path, raceId=race_id, mode=mode, source=source))


def predictions_for(entry):
    path = Path(entry['path'])
    return _read_predictions(str(path), int(entry['raceId']), entry['mode'],
                             entry['source'], path.stat().st_mtime_ns)


def add_actual_positions(predictions, results):
    """Join official race classifications for published forecasts, not lap-end ranks."""
    if 'actual_position' in predictions:
        return predictions.copy()
    actual = results[['driverId', 'positionDisplayOrder']].copy()
    if 'positionText' in results:
        actual.loc[results['positionText'].isin(['DNS', 'DNQ', 'DNPQ', 'WD']), 'positionDisplayOrder'] = float('nan')
    actual = actual.rename(columns={'positionDisplayOrder': 'actual_position'})
    return predictions.merge(actual, on='driverId', how='left', validate='one_to_one')


def render_breakdown(entry, predictions, key):
    """Keep the existing waterfall chart, but only for a saved fitted model."""
    with st.expander('Prediction breakdown'):
        if entry['source'] != 'Published forecast' or not (Path(entry['path']).parent / 'model.joblib').is_file():
            st.caption('No saved fitted model for this forecast. The historical backtest stores predictions, not fitted models or feature rows.')
            return
        names = dd.driver_names()
        driver = st.selectbox('Driver', predictions['driverId'].tolist(),
                              format_func=lambda d: names.get(d, d), key=f'{key}_breakdown_driver')
        if not st.toggle('Show feature contributions', key=f'{key}_breakdown_show'):
            return
        try:
            from visualizations.visualizations import plot_prediction_breakdown
            data, model = ct.load_breakdown_model(entry, predictions)
            fig = plot_prediction_breakdown(data.loc[data['driverId'].eq(driver)], model)
            st.plotly_chart(fig, width='stretch', key=f'{key}_breakdown_plot')
        except Exception as error:
            st.warning(f'Prediction breakdown unavailable: {error}')


def render_race_prediction(tbl, race, results, key):
    """Rankings card and common forecast selection for all race-analysis charts."""
    st.subheader('Predicted :red[Outcome]')
    try:
        catalog = prediction_catalog()
        entries = catalog.loc[catalog['raceId'].eq(race['id'])].set_index('mode', drop=False)
        modes = [m for m in ('post', 'pre') if m in entries.index]
        if not modes:
            st.caption('No saved race prediction. Historical backtests start in 2020; showing the official race classification instead.')
            if not results.empty:
                actual = results.sort_values('positionDisplayOrder')
                table = pd.DataFrame({
                    'Pos': actual['positionText'].fillna(actual['positionDisplayOrder'].astype(str)),
                    'Logo': [team_logo(t, race['year']) for t in actual['constructorId']],
                    'Name': actual['driverId'].map(tbl['drivers']).fillna(actual['driverId']),
                    'Const.': actual['constructorId'].map(tbl['teams']).fillna(actual['constructorId']),
                })
                if table['Logo'].notna().all():
                    table = table.drop(columns=['Const.'])
                ui.show_table(table, 'Driver', key=f'{key}_actual_rankings')
            return None, None
        mode = st.radio('Prediction timing', modes, horizontal=True,
                        format_func=lambda m: {'pre': 'Before qualifying', 'post': 'After qualifying'}[m],
                        key=f'{key}_mode')
        entry = entries.loc[mode].to_dict()
        predictions = add_actual_positions(predictions_for(entry), results)
        source_label = 'Saved forecast file' if entry['source'] == 'Published forecast' else 'Historical backtest (reconstructed forecast)'
        st.caption(f'{source_label} · Evo = actual places gained/lost relative to predicted finish.')
        table = ct.prediction_standings(predictions, tbl['drivers'], tbl['teams'],
                                        year=race['year'], logo_fn=team_logo)
        # Logos identify teams; remove redundant team name to leave more room.
        # Retain names if this season's logo assets are incomplete.
        if 'Logo' in table and table['Logo'].notna().all():
            table = table.drop(columns=['Const.'])
        ui.show_table(table, 'Driver', key=f'{key}_rankings')
        return predictions, entry
    except Exception as error:
        st.warning(f'Race prediction unavailable: {error}')
        return None, None


def _race_session(year, event_name):
    """Keep one session per browser session; no shared mutable tif1 cache."""
    import tif1
    identity = (int(year), str(event_name))
    saved = st.session_state.get('_race_analysis_session')
    if saved is None or saved[0] != identity:
        saved = (identity, tif1.get_session(year, event_name, 'Race'))
        st.session_state['_race_analysis_session'] = saved
    return saved[1]


@st.cache_data(show_spinner=False)
def _driver_database(modified):
    return dd._read('drivers')


def map_predictions(session, predictions, results):
    if predictions is None:
        return None
    path = dd.RAW_DIR / 'f1db-drivers.csv'
    drivers_db = _driver_database(path.stat().st_mtime_ns)
    mapping = ct.driver_mapping(predictions, results, session.drivers_df, drivers_db)
    return ct.attach_predictions(predictions, mapping)


def _driver_label(session, driver):
    names = session.drivers_df.set_index('Driver')['LastName']
    return f'{names.get(driver, driver)} ({driver})'


def _fastest_lap(session, year, event_name, key):
    st.markdown('##### Fastest lap vs. race average')
    st.caption('The average car is estimated from real telemetry at common lap distances. Up to four eligible laps per driver are sampled across the race; unavailable or incomplete telemetry is omitted.')
    laps = ct.eligible_laps(session.laps)
    if laps.empty:
        st.info('No eligible timed laps are available.')
        return
    fastest = laps.sort_values('Seconds').drop_duplicates('Driver')
    driver = st.selectbox('Driver', fastest['Driver'].tolist(),
                          format_func=lambda d: _driver_label(session, d), key=f'{key}_fast_driver')
    fastest_time = fastest.loc[fastest['Driver'].eq(driver), 'Seconds'].iloc[0]
    if st.toggle('Load fastest-lap animation', key=f'{key}_fast_load'):
        try:
            from visualizations.telemetry_animation import average_lap_profile
            with st.spinner('Loading sampled race telemetry…'):
                identity = (year, event_name)
                saved = st.session_state.get('_empirical_lap_reference')
                if saved is None or saved[0] != identity:
                    saved = (identity, average_lap_profile(session, laps))
                    st.session_state['_empirical_lap_reference'] = saved
                reference = saved[1]
                fig = ct.plot_fastest_vs_average(session, driver, year, event_name, reference=reference)
            mean_time = reference['time'][-1]
            a, b, c = st.columns(3)
            a.metric('Fastest eligible lap', f'{fastest_time:.3f} s')
            b.metric('Sample mean lap', f'{mean_time:.3f} s')
            c.metric('Time gained vs. mean', f'{mean_time-fastest_time:+.3f} s')
            st.caption(f"{reference['n_laps']} of {reference['attempted']} sampled laps usable, across {reference['n_drivers']} drivers ({len(laps)} eligible laps in total). Full eligible race mean: {laps['Seconds'].mean():.3f} s. Negative section gap favours the selected driver.")
            st.plotly_chart(fig, width='stretch', key=f'{key}_fast_plot')
        except Exception as error:
            st.warning(f'Fastest-lap animation unavailable: {error}')
    else:
        st.caption(f"Fastest eligible lap: {fastest_time:.3f} s · Full eligible race mean: {laps['Seconds'].mean():.3f} s. Load the animation to estimate the telemetry sample mean.")


def _overtakes(session, mapped, year, event_name, key):
    st.markdown('##### Overtake highlights')
    events = ct.find_overtake_candidates(session)
    has_predictions = mapped is not None and not mapped.empty
    if has_predictions:
        st.caption('A race-finishing forecast is not an overtake forecast. Highlights are ranked by the predicted finishing-position gap; an overtake supports or contradicts the predicted relative order. A late pass is preferred when the gap is tied.')
        highlights = ct.rank_model_overtakes(events, mapped, session.laps['LapNumber'].max(), limit_per_type=None)
        categories = ['Against predicted order', 'Supports predicted order']
        categories = [c for c in categories if c in highlights['Category'].values]
        if not categories:
            st.info('No model-matched overtake candidates for this race.')
            return
        category = st.radio('Highlight type', categories, horizontal=True, key=f'{key}_category')
        highlights = highlights.loc[highlights['Category'].eq(category)].reset_index(drop=True)
    else:
        st.caption('No matched race predictions; showing position-change candidates without model classification.')
        highlights = events.sort_values(['NewPosition', 'PositionsGained', 'LapNumber'], ascending=[True, False, False]).reset_index(drop=True)
    if highlights.empty:
        st.info('No suitable position-change candidates.')
        return
    # Keep all candidates accessible: the highest-ranked ones may lack replay telemetry.
    def event_label(i):
        e = highlights.iloc[i]
        first = _driver_label(session, e['GainedAhead'])
        second = _driver_label(session, e['FellBehind'])
        model = f" · predicted P{int(e['PredictedWinner'])} vs P{int(e['PredictedLoser'])} (gap {int(e['RankGap'])})" if has_predictions else ''
        return f"Lap {int(e['LapNumber'])} · {first} passes {second} for P{int(e['NewPosition'])}{model}"
    selected = st.selectbox('Select replay', list(range(len(highlights))), format_func=event_label, key=f'{key}_event_{category if has_predictions else "actual"}')
    event = highlights.iloc[selected]
    if has_predictions and event.get('FinalOrder', 'Unknown') != 'Unknown':
        st.caption(f"Official result: {event['FinalOrder'].lower()}.")
    st.caption('Candidates come from lap-end order changes, excluding recorded pit stops. Replay requires an approximate relative-distance crossing on the shared session clock. The lower graph shows the signed difference in lap progress (percentage points); negative means the overtaking driver is ahead. Playback is 2×.')
    # A button avoids loading telemetry for all candidates, and does not re-run on unrelated controls.
    if st.button('Load replay', key=f'{key}_replay_button'):
        identity = (key, int(event['LapNumber']), event['GainedAhead'], event['FellBehind'])
        st.session_state['_race_analysis_replay'] = identity
    identity = (key, int(event['LapNumber']), event['GainedAhead'], event['FellBehind'])
    if st.session_state.get('_race_analysis_replay') == identity:
        try:
            with st.spinner('Checking and loading overtake telemetry…'):
                if not ct.check_replay_crossing(session, event):
                    st.info('No matching telemetry crossing on this lap. Select another candidate.')
                    return
                from visualizations.telemetry_animation import telemetry_viz_2drivers_2modes
                fig = telemetry_viz_2drivers_2modes(year, event_name, event['GainedAhead'], event['FellBehind'], fps=12, lap_number=int(event['LapNumber']))
            st.plotly_chart(fig, width='stretch', key=f'{key}_replay_plot')
        except Exception as error:
            st.warning(f'Replay unavailable: {error}')


def render_telemetry_analysis(race, results, predictions, key, view):
    from visualizations.track_map import tif1_event_name, TIF1_FIRST_YEAR

    if race['year'] < TIF1_FIRST_YEAR:
        st.caption(f'Lap positions and telemetry are only available from {TIF1_FIRST_YEAR}.')
        return

    try:
        with st.spinner('Loading race session…'):
            event_name = tif1_event_name(race['year'], race['round'])
            if not event_name:
                st.info('No matching telemetry session for this race.')
                return
            session = _race_session(race['year'], event_name)
    except Exception as error:
        st.warning(f'Race session unavailable: {error}')
        return

    mapped = None
    if predictions is not None:
        try:
            mapped = map_predictions(session, predictions, results)
            if len(mapped) < len(predictions):
                st.caption(f'Matched {len(mapped)} of {len(predictions)} predicted drivers to telemetry.')
        except Exception as error:
            st.warning(f'Forecast-to-telemetry matching unavailable: {error}')

    if view == 'Position Changes':
        try:
            st.markdown('##### Position development')
            drivers = sorted(session.drivers_df['Driver'].unique())
            selected = st.selectbox(
                'Highlight driver', [None] + drivers,
                format_func=lambda d: 'All drivers' if d is None else _driver_label(session, d),
                key=f'{key}_position_driver'
            )

            if mapped is not None and not mapped.empty:
                st.caption('Diamonds show predicted finishing positions, not predicted lap-by-lap trajectories.')

            fig = ct.plot_positions_with_predictions(
                session, mapped, race['year'], event_name, selected
            )
            st.plotly_chart(fig, width='stretch', key=f'{key}_position_plot')

        except Exception as error:
            st.warning(f'Position development unavailable: {error}')

    elif view == 'Telemetry':
        mode = st.radio(
            'Telemetry view',
            ['Fastest lap vs. average', 'Overtake highlights'],
            horizontal=True,
            key=f'{key}_telemetry_mode'
        )

        try:
            if mode == 'Fastest lap vs. average':
                _fastest_lap(session, race['year'], event_name, key)
            else:
                _overtakes(session, mapped, race['year'], event_name, key)
        except Exception as error:
            st.warning(f'Telemetry analysis unavailable: {error}')


def render_race_report(tbl, season, rnd, archive=False, key=''):
    from visualizations.track_map import TIF1_FIRST_YEAR

    race = sd.race_info(tbl, sd.race_id_for(tbl, season, rnd))

    key = f'{key}{race["id"]}'
    results = tbl['results'].loc[
        tbl['results']['raceId'].eq(race['id'])
    ].copy()

    with st.container(border=True):
        st.subheader("Race :red[Result]")
        ui.show_race_results(sd.race_result_table(tbl, race["id"]))

    with st.expander("Race predictions"):
        predictions, entry = render_race_prediction(
            tbl, race, results, key
        )

    if entry is not None:
        render_breakdown(entry, predictions, key)
    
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

    for view in ("Position Changes", "Telemetry"):
        if tabs[view].open:
            with tabs[view]:
                render_telemetry_analysis(
                    race, results, predictions, key, view
                )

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
