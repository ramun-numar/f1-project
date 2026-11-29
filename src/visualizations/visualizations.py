from pathlib import Path
import json
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from data import dashboard_data as dd
from visualizations.theme import TEAM_COLORS

# Designed by AI
# Coded by Human :)
# Copied from the Jupyter Notebook


# F1 DESIGN
BACKGROUND = "#101014"
GRID = "#303038"
WHITE = "#FFFFFF"
MUTED = "#AAAAAA"
GREEN = "#19B99B"
RED = "#E5484D"
BLUE = "#5695E8"


def f1_style(fig, title, subtitle, height=600):
    # Apply consistent F1 styling to all plots.

    fig.update_layout(
        title=dict(
            text=(
                f"<b>F1 / {title}</b>"
                f"<br><span style='font-size:14px;color:{MUTED}'>"
                f"{subtitle}</span>"
            ),
            font=dict(size=23, color=WHITE),
            x=0.04,
            y=0.97,
            xanchor="left",
            yanchor="top"
        ),
        template="plotly_dark",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(family="Arial", color=WHITE, size=13),
        height=height,
        margin=dict(l=180, r=70, t=120, b=70),
        showlegend=False
    )

    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont=dict(color=MUTED)
    )

    fig.update_yaxes(
        showgrid=False,
        tickfont=dict(color=WHITE, size=13)
    )

    return fig


def feature_group(name):
    # Group model features into readable categories.

    name = str(name).split("__", 1)[-1]

    if name in ("gridPositionNumber", "grid_fraction", "grid_street", "pit_lane"):
        return "Starting grid"
    if name.startswith(("qualifying", "qualification", "quali", "q1", "q2", "q3")):
        return "Qualifying"
    if name.startswith("driverId_"):
        return "Driver identity"
    if name.startswith("constructorId_"):
        return "Constructor"
    if name.startswith("driver_"):
        return "Driver history"
    if name.startswith("team_"):
        return "Team performance"
    if name.startswith(("circuit", "course", "turns", "scheduledLaps", "street")):
        return "Circuit characteristics"

    return "Other features"


# GRAPH 1: PREDICTED RACE RESULTS

def plot_race_results(prediction_data):
    """Legacy Plotly API: return a standings table, never a ranking bar chart.

    Streamlit pages use ui.show_table for the native standings design.
    """
    table = prediction_standings(prediction_data, driver_names=dd.driver_names())
    return plot_prediction_standings(table)


# GRAPH 2: PREDICTION BREAKDOWN

def plot_prediction_breakdown(driver, race_model):

    if len(driver) != 1:
        raise ValueError("driver must contain exactly one row")

    # Get fitted model components
    preprocessor = race_model.named_steps["preprocessor"]
    ridge = race_model.named_steps["regression"]

    # Transform selected driver's features
    feature_columns = list(preprocessor.feature_names_in_)
    transformed = preprocessor.transform(driver[feature_columns])

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    values = np.asarray(transformed).ravel()
    names = preprocessor.get_feature_names_out()
    coefficients = np.asarray(ridge.coef_).ravel()

    if len(values) != len(coefficients):
        raise ValueError("Feature count does not match coefficients")

    # Calculate and group contributions
    contributions = pd.DataFrame({
        "feature": names,
        "contribution": values * coefficients
    })

    contributions["group"] = contributions["feature"].map(feature_group)

    grouped = (
        contributions.groupby("group")["contribution"]
        .sum()
        .sort_values()
    )

    intercept = float(np.asarray(ridge.intercept_).item())
    predicted_score = intercept + grouped.sum()
    driver_id = str(driver["driverId"].iloc[0])
    driver_name = dd.driver_names().get(driver_id, driver_id)

    # Create waterfall chart
    fig = go.Figure(go.Waterfall(
        orientation="h",
        y=["Intercept", *grouped.index, "Prediction"],
        x=[intercept, *grouped.values, 0],
        measure=["absolute"] + ["relative"] * len(grouped) + ["total"],

        decreasing={"marker": {"color": GREEN}},
        increasing={"marker": {"color": RED}},
        totals={"marker": {"color": BLUE}},

        connector={"line": {
            "color": "#555560",
            "width": 1,
            "dash": "dot"
        }},

        textposition="outside",
        text=(
            [f"{intercept:.3f}"]
            + [f"{v:+.3f}" for v in grouped]
            + [f"{predicted_score:.3f}"]
        ),
        textfont=dict(color=WHITE, size=13)
    ))

    fig = f1_style(
        fig,
        title="PREDICTION BREAKDOWN",
        subtitle=f"Driver: {driver_name} | Ridge Regression Feature Contributions",
        height=600
    )

    fig.update_layout(waterfallgap=0.35)

    fig.update_xaxes(
        title="Predicted finish fraction",
        zeroline=True,
        zerolinecolor="#666666"
    )

    fig.update_yaxes(autorange="reversed")

    return fig

def plot_position_development(year, circuit, selected_driver=None, race_id=None):
    session = tif1.get_session(year, circuit, "Race")
    driver_names = session.drivers_df.set_index("Driver")["LastName"].to_dict()

    # use constructor identities from this race so mid-season team changes remain correct
    results = dd._read("races-race-results")
    results = results.loc[results["year"].eq(year)]
    if race_id is None:
        calendar = dd._read("races")
        names = dd._read("grands-prix").set_index("id")["fullName"]
        matches = calendar.loc[
            calendar["year"].eq(year)
            & calendar["grandPrixId"].map(names).eq(circuit), "id"
        ]
        results = results.loc[results["raceId"].isin(matches)]
    else:
        results = results.loc[results["raceId"].eq(race_id)]

    reference = dd._read("drivers")[["id", "abbreviation", "lastName"]]
    results = results.merge(reference, left_on="driverId", right_on="id", how="left")
    results = results.sort_values("positionDisplayOrder", kind="stable")
    teams = results.set_index("abbreviation")["constructorId"].to_dict()
    driver_names.update(results.set_index("abbreviation")["lastName"].dropna().to_dict())
    team_leaders = set(results.drop_duplicates("constructorId")["abbreviation"])
    colors = TEAM_COLORS.get(int(year), {})

    # prepare lap positions and include the starting grid at lap zero
    positions = session.laps[["Driver", "LapNumber", "Position"]].dropna().copy()
    grid = session.results[["Abbreviation", "GridPosition"]].rename(
        columns={"Abbreviation": "Driver", "GridPosition": "Position"}
    ).copy()
    grid["LapNumber"] = 0
    field_size = session.results["Abbreviation"].dropna().nunique()
    if field_size == 0:
        raise ValueError("No race participants available")

    positions = pd.concat([positions, grid], ignore_index=True).dropna()
    positions = positions.loc[positions["Position"].between(1, field_size)]
    positions = positions.sort_values(["Driver", "LapNumber"])
    if positions.empty:
        raise ValueError("No race positions available")

    fig = go.Figure()
    for driver in sorted(positions["Driver"].unique()):
        data = positions.loc[positions["Driver"].eq(driver)]
        highlighted = selected_driver is None or driver == selected_driver
        fig.add_trace(go.Scatter(
            x=data["LapNumber"],
            y=data["Position"],
            mode="lines",
            name=driver_names.get(driver, driver),
            opacity=0.85 if selected_driver is None else (1 if highlighted else 0.4),
            line=dict(
                color=colors.get(teams.get(driver), "#999999"),
                width=4 if selected_driver == driver else 2,
                dash="solid" if driver in team_leaders or driver not in teams else "dash",
            ),
            hovertemplate=(
                f"<b>{driver_names.get(driver, driver)}</b>"
                "<br>Lap %{x}<br>Position P%{y}<extra></extra>"
            ),
        ))

    fig = f1_style(
        fig,
        title="RACE POSITION CHANGES",
        subtitle=f"{year} {circuit} | Lap-by-Lap Race Positions",
        height=650,
    )
    fig.update_layout(
        paper_bgcolor="#0B0B10", plot_bgcolor="#0B0B10",
        margin=dict(l=65, r=35, t=115, b=100), hovermode="closest",
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(size=11)),
    )
    fig.update_xaxes(
        title="Lap · 0 = starting grid", dtick=5,
        range=[0, max(1, positions["LapNumber"].max())],
        rangeslider_visible=False,
    )
    # fix the ticks to real positions rather than letting plotly add zero or an extra row
    fig.update_yaxes(
        title="Position", autorange=False, range=[field_size + 0.5, 0.5],
        tickmode="array", tickvals=list(range(1, field_size + 1)),
        showgrid=True, gridcolor="#2A2A35",
    )
    
    fig.update_layout(
        title_text="",
        margin=dict(t=20),
    )

    return fig


# Notebook: connect_telemetry_to_predictions
# 1. Load predictions for all available races

def load_prediction_catalog(project_dir):
    """One saved forecast per race/mode; direct > legacy newest > backtest."""
    root = Path(project_dir)
    rows = {}
    backtest = root / 'data/evaluation/race_backtest_predictions.csv'
    if backtest.is_file():
        historical = pd.read_csv(backtest, usecols=['raceId', 'mode'])
        for race_id, mode in historical.drop_duplicates().itertuples(index=False, name=None):
            rows[int(race_id), mode] = dict(raceId=int(race_id), mode=mode,
                source='Historical backtest', path=backtest)
    base = root / 'data/predictions'
    # Repository supports both layouts. Process legacy first, newest last.
    legacy = sorted(base.glob('[0-9][0-9][0-9][0-9]/*/*/*/metadata.json'),
                    key=lambda p: (p.parent.name, str(p)))
    direct = sorted(base.glob('[0-9][0-9][0-9][0-9]/*/*/metadata.json'))
    for path in legacy + direct:
        meta = json.loads(path.read_text(encoding='utf-8'))
        prediction_path = path.parent / 'prediction.csv'
        if prediction_path.is_file() and meta['mode'] in ('pre', 'post'):
            key = int(meta['race_id']), meta['mode']
            rows[key] = dict(raceId=key[0], mode=key[1],
                             source='Published forecast', path=prediction_path)
    return pd.DataFrame(list(rows.values()), columns=['raceId', 'mode', 'source', 'path'])


def race_choices(calendar, results, catalog):
    """All completed races, plus races with saved predictions (including upcoming)."""
    choices = calendar.loc[calendar['id'].isin(results['raceId']) |
                           calendar['id'].isin(catalog['raceId']),
                           ['id', 'year', 'round', 'officialName']].copy()
    choices['completed'] = choices['id'].isin(results['raceId'])
    choices['has_predictions'] = choices['id'].isin(catalog['raceId'])
    return choices.sort_values(['year', 'round'], ascending=False)


def load_race_predictions(entry):
    data = pd.read_csv(entry['path'])
    data = data.loc[data['raceId'].eq(entry['raceId'])].copy()
    if 'mode' in data:
        data = data.loc[data['mode'].eq(entry['mode'])].copy()
    if data.empty or data['driverId'].duplicated().any():
        raise ValueError('Expected one prediction per driver for the selected race and mode.')
    rank = pd.to_numeric(data['predicted_position'], errors='coerce')
    if rank.isna().any() or rank.duplicated().any() or not np.equal(rank, np.floor(rank)).all() or (rank <= 0).any():
        raise ValueError('Predicted positions must be unique and non-missing.')
    data['predicted_position'] = rank.astype(int)
    return data.sort_values('predicted_position').reset_index(drop=True)


def load_breakdown_model(entry, prediction_data):
    """Read an existing fitted model only. Never fit or regenerate predictions."""
    if entry['source'] != 'Published forecast':
        raise FileNotFoundError('The backtest CSV contains scores, but not fitted models or feature rows. A saved model and feature rows are required for the breakdown.')
    import joblib
    path = Path(entry['path']).parent / 'model.joblib'
    if not path.is_file():
        raise FileNotFoundError(path)
    return prediction_data, joblib.load(path)


# 2. Standings-style ranking

def prediction_standings(predictions, driver_names=None, team_names=None,
                         results=None, year=None, logo_fn=None):
    """DataFrame compatible with the project's ui.show_table().

    Evo is actual places gained relative to the forecast (not championship Evo).
    """
    driver_names = {} if driver_names is None else driver_names
    team_names = {} if team_names is None else team_names
    data = predictions.sort_values('predicted_position').copy()
    if results is not None and 'actual_position' not in data:
        actual = results[['driverId', 'positionDisplayOrder']].copy()
        if 'positionText' in results:
            actual.loc[results['positionText'].isin(['DNS', 'DNQ', 'DNPQ', 'WD']), 'positionDisplayOrder'] = np.nan
        data = data.merge(actual.rename(columns={'positionDisplayOrder': 'actual_position'}),
                          on='driverId', how='left', validate='one_to_one')
    table = pd.DataFrame({'Pos': data['predicted_position'].astype(int),
                          'Name': data['driverId'].map(driver_names).fillna(data['driverId']),
                          'Const.': data['constructorId'].map(team_names).fillna(data['constructorId'])})
    if logo_fn is not None and year is not None:
        table.insert(1, 'Logo', [logo_fn(team, year) for team in data['constructorId']])
    if 'actual_position' in data and data['actual_position'].notna().any():
        table['Actual'] = data['actual_position'].astype('Int64')
        table['Evo'] = (data['predicted_position'] - data['actual_position']).astype(float)
    # ui.show_table's existing Evo formatter uses a dash for NaN.
    return table.reset_index(drop=True)


def plot_prediction_standings(table):
    """Notebook preview. The app should use ui.show_table for native team logos."""
    table = table.drop(columns=['Logo'], errors='ignore').rename(columns={'Name': 'Driver', 'Pos': 'Pos.'}).copy()
    if 'Evo' in table:
        table['Evo'] = table['Evo'].map(lambda v: '–' if pd.isna(v) or v == 0 else f'▲ {int(v)}' if v > 0 else f'▼ {int(-v)}')
    evo = table.get('Evo', pd.Series('', index=table.index))
    colors = [['#19B99B' if str(x).startswith('▲') else '#E5484D' if str(x).startswith('▼') else '#AAAAAA' for x in evo] if c == 'Evo' else ['#FFFFFF'] * len(table) for c in table.columns]
    values = [table[c].astype(object).where(table[c].notna(), '–').tolist() for c in table.columns]
    fig = go.Figure(go.Table(header=dict(values=list(table.columns), fill_color='#17171E', align='left', font=dict(color='#AAAAAA', size=14), line_color='#25252E', height=36), cells=dict(values=values, fill_color='#101014', align='left', font=dict(color=colors, size=14), line_color='#25252E', height=33)))
    fig.update_layout(template='plotly_dark', paper_bgcolor='#101014', margin=dict(l=5, r=5, t=45, b=5), height=90 + 33 * len(table), title='Predicted finishing order')
    return fig


# 3. Connect the identifiers (F1DB driver IDs vs. tif1 abbreviations)

def normalized_name(value):
    if pd.isna(value):
        return ''
    value = unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]', '', value)


def driver_mapping(predictions, race_results, tif_drivers, drivers_db=None):
    """Match race-specific car numbers first, then exact normalized full names.
    Never guess from a partial surname or a driver's current number.
    """
    participants = predictions[['driverId']].merge(race_results.drop_duplicates('driverId'), on='driverId', how='left')
    tif = tif_drivers.copy()
    tif['number'] = pd.to_numeric(tif['DriverNumber'], errors='coerce')
    tif['full_name'] = (tif['FirstName'].map(normalized_name) + tif['LastName'].map(normalized_name)).where(tif['FirstName'].notna() & tif['LastName'].notna(), '')
    number_col = next((c for c in ['driverNumber', 'number'] if c in participants), None)
    if drivers_db is not None and {'firstName', 'lastName'}.issubset(drivers_db.columns):
        id_col = 'id' if 'id' in drivers_db else 'driverId'
        names = drivers_db.set_index(id_col)
        full_names = (names['firstName'].map(normalized_name) + names['lastName'].map(normalized_name)).where(names['firstName'].notna() & names['lastName'].notna(), '')
    else:
        full_names = pd.Series(dtype=str)
    rows = []
    for _, p in participants.iterrows():
        number = pd.to_numeric(p.get(number_col), errors='coerce') if number_col else np.nan
        by_number = tif.loc[tif['number'].eq(number)] if pd.notna(number) else tif.iloc[0:0]
        name = full_names.get(p['driverId'], '')
        by_name = tif.loc[tif['full_name'].eq(name)] if name else tif.iloc[0:0]
        if len(by_number) == 1 and len(by_name) == 1 and by_number['Driver'].iloc[0] != by_name['Driver'].iloc[0]:
            match, method = None, 'Conflict'
        elif len(by_number) == 1:
            match, method = by_number['Driver'].iloc[0], 'Race number'
        elif len(by_name) == 1:
            match, method = by_name['Driver'].iloc[0], 'Full name'
        else:
            match, method = None, 'Unmatched'
        rows.append({'driverId': p['driverId'], 'Driver': match, 'MatchMethod': method})
    mapping = pd.DataFrame(rows)
    duplicate = mapping['Driver'].notna() & mapping['Driver'].duplicated(keep=False)
    mapping.loc[duplicate, ['Driver', 'MatchMethod']] = [None, 'Ambiguous']
    return mapping


def attach_predictions(predictions, mapping):
    return predictions.merge(mapping, on='driverId', validate='one_to_one').dropna(subset=['Driver']).reset_index(drop=True)


# 4. Actual lap positions vs. predicted finishing order

def race_positions(session):
    positions = session.laps[['Driver', 'LapNumber', 'Position']].dropna().copy()
    for c in ['LapNumber', 'Position']:
        positions[c] = pd.to_numeric(positions[c], errors='coerce')
    grid = session.results[['Abbreviation', 'GridPosition']].rename(columns={'Abbreviation': 'Driver', 'GridPosition': 'Position'}).assign(LapNumber=0)
    positions = pd.concat([positions, grid], ignore_index=True)
    for c in ['LapNumber', 'Position']:
        positions[c] = pd.to_numeric(positions[c], errors='coerce')
    positions = positions.dropna()
    positions = positions.loc[positions['Position'].gt(0)].drop_duplicates(['Driver', 'LapNumber'], keep='last')
    return positions.sort_values(['Driver', 'LapNumber']).reset_index(drop=True)



# 5. Model-informed overtakes

def find_overtake_candidates(session):
    pos = race_positions(session).pivot(index='LapNumber', columns='Driver', values='Position')
    laps = session.laps
    pit = laps['PitInTime'].notna() | laps['PitOutTime'].notna()
    pit_set = set(zip(laps.loc[pit, 'Driver'], laps.loc[pit, 'LapNumber']))
    events = []
    for lap in pos.index:
        if lap <= 1 or lap - 1 not in pos.index:
            continue
        before, after = pos.loc[lap - 1], pos.loc[lap]
        for i, a in enumerate(pos.columns):
            for b in pos.columns[i + 1:]:
                if pd.isna([before[a], before[b], after[a], after[b]]).any():
                    continue
                if before[a] > before[b] and after[a] < after[b]:
                    winner, loser = a, b
                elif before[b] > before[a] and after[b] < after[a]:
                    winner, loser = b, a
                else:
                    continue
                if any((d, l) in pit_set for d in (winner, loser) for l in (lap-1, lap)):
                    continue
                events.append(dict(LapNumber=int(lap), GainedAhead=winner, FellBehind=loser, NewPosition=int(after[winner]), PositionsGained=int(before[winner]-after[winner])))
    return pd.DataFrame(events, columns=['LapNumber', 'GainedAhead', 'FellBehind', 'NewPosition', 'PositionsGained'])


def rank_model_overtakes(events, mapped, last_lap, limit_per_type=4):
    """Rank by predicted position gap; separate supportive and contrary moves."""
    ranks = mapped.set_index('Driver')['predicted_position'] if mapped is not None else pd.Series(dtype=float)
    data = events.copy()
    data['PredictedWinner'] = data['GainedAhead'].map(ranks)
    data['PredictedLoser'] = data['FellBehind'].map(ranks)
    data = data.dropna(subset=['PredictedWinner', 'PredictedLoser']).copy()
    data['PredictionGap'] = data['PredictedLoser'] - data['PredictedWinner']
    data = data.loc[data['PredictionGap'].ne(0)].copy()
    data['Category'] = np.where(data['PredictionGap'].gt(0), 'Supports predicted order', 'Against predicted order')
    data['RankGap'] = data['PredictionGap'].abs().astype(int)
    if mapped is not None and 'actual_position' in mapped:
        actual = mapped.set_index('Driver')['actual_position']
        actual_gap = data['FellBehind'].map(actual) - data['GainedAhead'].map(actual)
        data['FinalOrder'] = np.select([actual_gap.gt(0), actual_gap.lt(0)], ['Overtaker finished ahead', 'Overtaker finished behind'], default='Unknown')
    data['RaceProgress'] = data['LapNumber'] / max(last_lap, 1)
    data['Headline'] = data.apply(lambda r: f"{r['GainedAhead']} (pred. P{int(r['PredictedWinner'])}) moves ahead of {r['FellBehind']} (pred. P{int(r['PredictedLoser'])})", axis=1) if not data.empty else pd.Series(dtype=str)
    data = data.sort_values(['RankGap', 'RaceProgress', 'NewPosition'], ascending=[False, False, True])
    if limit_per_type is not None:
        data = data.groupby('Category', sort=False).head(limit_per_type)
    return data.sort_values(['Category', 'RankGap', 'RaceProgress'], ascending=[True, False, False]).reset_index(drop=True)


# 6. Fastest lap vs. the race's mean lap time

def eligible_laps(laps):
    """Use completed timed laps; exclude opening laps, pit and non-green laps when flags exist."""
    data = laps.copy()
    data['LapNumber'] = pd.to_numeric(data['LapNumber'], errors='coerce')
    data['Seconds'] = pd.to_timedelta(data['LapTime'], errors='coerce').dt.total_seconds()
    keep = data['Seconds'].gt(0) & np.isfinite(data['Seconds']) & data['LapNumber'].gt(1)
    for c in ['PitInTime', 'PitOutTime']:
        if c in data:
            keep &= data[c].isna()
    if 'TrackStatus' in data and data['TrackStatus'].notna().any():
        keep &= data['TrackStatus'].astype(str).str.fullmatch(r'1+(?:\.0)?', na=False)
    if 'IsAccurate' in data and data['IsAccurate'].notna().any():
        keep &= data['IsAccurate'].astype(str).str.lower().isin(['true', '1', '1.0'])
    if 'Deleted' in data:
        keep &= ~data['Deleted'].astype(str).str.lower().isin(['true', '1', '1.0'])
    return data.loc[keep].drop_duplicates(['Driver', 'LapNumber']).copy()


def fastest_vs_average_data(session, driver, reference=None):
    from visualizations.telemetry_animation import lap_profile, average_lap_profile
    laps = eligible_laps(session.laps)
    driver_laps = laps.loc[laps['Driver'].eq(driver)]
    if driver_laps.empty:
        raise ValueError('No eligible timed lap for the selected driver.')
    fastest = driver_laps.loc[driver_laps['Seconds'].idxmin()]
    if reference is None:
        reference = average_lap_profile(session, laps)
    fast = lap_profile(session, driver, fastest['LapNumber'], fastest['Seconds'], reference['distance'])
    tel = session.get_driver(driver).get_lap(int(fastest['LapNumber'])).telemetry
    valid = tel.loc[tel['RelativeDistance'].gt(.01), ['Distance','RelativeDistance']].dropna()
    length = float((valid['Distance']/valid['RelativeDistance']).median())
    if not np.isfinite(length) or length <= 0:
        raise ValueError('No valid circuit distance.')
    return dict(distance=reference['distance'], fast=fast, mean=reference, lap_distance=length,
                fast_time=fast['time'][-1], mean_time=reference['time'][-1], lap_number=int(fastest['LapNumber']),
                n_laps=reference['n_laps'], n_drivers=reference['n_drivers'])


def plot_fastest_vs_average(session, driver, year, circuit, fps=12, reference=None):
    from visualizations.telemetry_animation import render_average_lap
    data = fastest_vs_average_data(session, driver, reference)
    return render_average_lap(session, data, driver, year, circuit, fps)


def plot_positions_with_predictions(session, mapped, year, circuit, selected_driver=None):
    positions = race_positions(session)
    if positions.empty:
        raise ValueError('No lap positions available.')
    drivers = session.drivers_df.set_index('Driver')
    ranks = mapped.set_index('Driver')['predicted_position'] if mapped is not None and not mapped.empty else pd.Series(dtype=float)
    finish = int(positions['LapNumber'].max())
    fig = go.Figure()
    palette = ['#E5484D', '#5695E8', '#19B99B', '#FF9D32', '#C19BFF', '#E0DC6B']
    for i, (driver, group) in enumerate(positions.groupby('Driver')):
        name = drivers['LastName'].get(driver, driver)
        color = str(drivers['TeamColor'].get(driver, '') if 'TeamColor' in drivers else '').lstrip('#')
        color = '#' + color if re.fullmatch(r'[0-9a-fA-F]{6}', color) else palette[i % len(palette)]
        rank = ranks.get(driver, np.nan)
        active = selected_driver is None or selected_driver == driver
        pred = f'P{int(rank)}' if pd.notna(rank) else 'Unavailable'
        delta = rank - group['Position'] if pd.notna(rank) else pd.Series(np.nan, index=group.index)
        gap_text = [f'{v:+.0f}' if pd.notna(v) else '–' for v in delta]
        fig.add_scatter(x=group['LapNumber'], y=group['Position'], mode='lines', name=name,
                        legendgroup=driver, opacity=.9 if active else .15,
                        line=dict(color=color, width=3 if selected_driver == driver else 2),
                        customdata=gap_text, hovertemplate=f'{name} · Lap %{{x}}<br>Actual P%{{y}}<br>Predicted finish: {pred}<br>Positions above/below finish target: %{{customdata}}<extra></extra>')
        if pd.notna(rank) and active:
            fig.add_scatter(x=[finish+2], y=[rank], mode='markers+text', text=[driver], textposition='middle right',
                            name=f'{name} predicted finish', showlegend=False, legendgroup=driver,
                            marker=dict(color=color, symbol='diamond-open', size=11, line=dict(width=2)),
                            hovertemplate=f'{name}<br>Predicted finish P%{{y}}<extra></extra>', cliponaxis=False)
    laps = sorted(positions['LapNumber'].astype(int).unique())
    fig.add_vline(x=laps[0], line_dash='dot', line_color='#AAAAAA', opacity=.5)
    description = 'Actual laps and predicted finishing order' if ranks.notna().any() else 'Actual lap-by-lap positions'
    fig.update_layout(template='plotly_dark', paper_bgcolor='#101014', plot_bgcolor='#101014', height=800,
                      title=dict(text=f'<b>F1 / RACE POSITION DEVELOPMENT</b><br><span style="font-size:14px">{year} {circuit} · {description}</span>'),
                      # Leave separate rows for the x-axis title, legend and lap slider.
                      margin=dict(l=55, r=80, t=100, b=240),
                      legend=dict(orientation='h', y=-.16, yanchor='top', groupclick='togglegroup'),
                      sliders=[dict(
                          active=0, x=.05, y=-.34, yanchor='top', len=.9,
                          pad={'t': 8}, currentvalue={'prefix': 'Lap: '},
                          steps=[dict(method='relayout',
                                      args=[{'shapes[0].x0': lap, 'shapes[0].x1': lap}],
                                      label=str(lap)) for lap in laps]
                      )])
    if ranks.notna().any():
        fig.add_vline(x=finish+1, line_dash='dot', line_color='#777780')
        fig.add_annotation(x=finish+2, y=1.03, yref='paper', text='Forecast', showarrow=False, font=dict(color='#AAAAAA',size=11))
    fig.update_xaxes(title='Race lap', range=[0, finish+5] if ranks.notna().any() else [0,finish+1], tickmode='array',tickvals=list(range(0,finish+1,5)), gridcolor='#303038')
    fig.update_yaxes(title='Position', autorange='reversed', dtick=1, gridcolor='#303038')
    return fig


def check_replay_crossing(session, event):
    """Same-lap, same-session-clock check; not proof of an on-track pass."""
    lap = int(event['LapNumber'])
    traces = []
    for driver in (event['GainedAhead'], event['FellBehind']):
        tel = session.get_driver(driver).get_lap(lap).telemetry
        tel = tel.dropna(subset=['SessionTime','RelativeDistance','X','Y']).sort_values('SessionTime').drop_duplicates('SessionTime')
        if len(tel) < 2:
            return False
        traces.append((tel['SessionTime'].dt.total_seconds().to_numpy(), tel['RelativeDistance'].to_numpy()))
    start = max(t[0][0] for t in traces)
    end = min(t[0][-1] for t in traces)
    if end <= start:
        return False
    clock = np.arange(start, end, .1)
    if len(clock) < 2:
        return False
    diff = np.interp(clock, *traces[0]) - np.interp(clock, *traces[1])
    return bool(diff[0] < 0 and (diff >= 0).any())
