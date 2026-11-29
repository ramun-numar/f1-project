"""Connect saved race predictions to race telemetry. No Streamlit dependencies."""
from pathlib import Path
import json
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go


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


def fastest_vs_average_data(session, driver):
    laps = eligible_laps(session.laps)
    if laps.empty:
        raise ValueError('No eligible race laps for the average benchmark.')
    driver_laps = laps.loc[laps['Driver'].eq(driver)]
    if driver_laps.empty:
        raise ValueError('No eligible timed lap for the selected driver.')
    fastest = driver_laps.loc[driver_laps['Seconds'].idxmin()]
    telemetry = session.get_driver(driver).get_lap(int(fastest['LapNumber'])).telemetry
    telemetry = telemetry.dropna(subset=['Time', 'X', 'Y']).sort_values('Time').drop_duplicates('Time').copy()
    if len(telemetry) < 2:
        raise ValueError('Not enough fastest-lap telemetry.')
    times = pd.to_timedelta(telemetry['Time']).dt.total_seconds().to_numpy()
    times -= times[0]
    if times[-1] <= 0:
        raise ValueError('Invalid telemetry duration.')
    fast_time = float(fastest['Seconds'])
    mean_time = float(laps['Seconds'].mean())
    if abs(times[-1] - fast_time) > 2:
        raise ValueError('Telemetry duration differs from the recorded lap time by more than 2 seconds.')
    fast_clock = times / times[-1] * fast_time
    # Ghost uses the same trajectory, stretched to the observed mean duration.
    # It is not an observed average speed profile or a real car.
    ghost_clock = fast_clock * mean_time / fast_time
    return dict(telemetry=telemetry, fast_clock=fast_clock, ghost_clock=ghost_clock, fast_time=fast_time, mean_time=mean_time, lap_number=int(fastest['LapNumber']), n_laps=len(laps), n_drivers=laps['Driver'].nunique())


def plot_fastest_vs_average(session, driver, year, circuit, fps=12):
    if fps <= 0:
        raise ValueError('fps must be positive.')
    data = fastest_vs_average_data(session, driver)
    tel = data['telemetry']
    track = session.get_circuit_info().track
    end = max(data['fast_time'], data['mean_time'])
    clock = np.r_[np.arange(0, end, 1/fps), end]
    xy = [(np.interp(clock, data[k], tel['X']), np.interp(clock, data[k], tel['Y'])) for k in ['fast_clock', 'ghost_clock']]
    fig = go.Figure(go.Scatter(x=track['X'], y=track['Y'], mode='lines', line=dict(color='#666674', width=5), name='Circuit', hoverinfo='skip'))
    for (x, y), name, color, symbol in zip(xy, [f'{driver} fastest eligible lap', 'Mean-time ghost (synthetic)'], ['#E5484D', '#36A3FF'], ['diamond', 'circle-open']):
        fig.add_scatter(x=[x[0]], y=[y[0]], mode='markers', name=name, marker=dict(color=color, symbol=symbol, size=13), hoverinfo='skip')
    fig.frames = [go.Frame(data=[go.Scatter(x=[x[i]], y=[y[i]]) for x,y in xy], traces=[1,2]) for i in range(len(clock))]
    fig.update_layout(template='plotly_dark', paper_bgcolor='#101014', plot_bgcolor='#101014', height=620, title=dict(text=f'<b>F1 / FASTEST LAP VS. RACE AVERAGE</b><br><span style="font-size:13px">{year} {circuit} · {driver} lap {data["lap_number"]}: {data["fast_time"]:.3f}s · Mean: {data["mean_time"]:.3f}s<br>{data["n_laps"]} eligible laps, {data["n_drivers"]} drivers · Difference: {data["mean_time"]-data["fast_time"]:+.3f}s</span>'), margin=dict(l=20,r=20,t=100,b=95), legend=dict(orientation='h', y=-0.03), updatemenus=[dict(type='buttons', direction='left', x=.5, xanchor='center', y=-.14, buttons=[dict(label='▶ Play', method='animate', args=[None, {'frame':{'duration':1000/fps,'redraw':True},'transition':{'duration':0},'fromcurrent':True}]),dict(label='Ⅱ Pause',method='animate',args=[[None],{'frame':{'duration':0,'redraw':False},'mode':'immediate'}])])])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor='x', scaleratio=1)
    return fig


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
    fig.update_layout(template='plotly_dark', paper_bgcolor='#101014', plot_bgcolor='#101014', height=670,
                      title=dict(text=f'<b>F1 / RACE POSITION DEVELOPMENT</b><br><span style="font-size:14px">{year} {circuit} · Actual laps and predicted finishing order</span>'),
                      margin=dict(l=55,r=80,t=100,b=110), legend=dict(orientation='h', y=-.19, groupclick='togglegroup'),
                      sliders=[dict(active=0, x=.05,y=-.08,len=.9,currentvalue={'prefix':'Lap: '},steps=[dict(method='relayout',args=[{'shapes[0].x0':lap,'shapes[0].x1':lap}],label=str(lap)) for lap in laps])])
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
