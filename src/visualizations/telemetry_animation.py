# Telemetry visualization functions copied from the notebook

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tif1


def get_overtake_highlights(year, circuit):

    session = tif1.get_session(year, circuit, "Race")
    driver_names = session.drivers_df.set_index("Driver")["LastName"].to_dict()
    laps = session.laps.copy()

    # Prepare position data
    positions = laps[["Driver", "LapNumber", "Position"]].copy()
    positions = positions.dropna().sort_values(["Driver", "LapNumber"])

    # Add starting grid as lap 0
    grid = session.results[["Abbreviation", "GridPosition"]].copy()

    grid = grid.rename(columns={
        "Abbreviation": "Driver",
        "GridPosition": "Position"
    })

    grid["LapNumber"] = 0

    positions = pd.concat([positions, grid], ignore_index=True)
    positions = positions[positions["Position"] > 0]
    positions = positions.sort_values(["Driver", "LapNumber"])

    # Position table
    pos = positions.pivot_table(
        index="LapNumber", columns="Driver", values="Position"
    )

    # Identify pit-stop laps
    pit = laps["PitInTime"].notna() | laps["PitOutTime"].notna()
    pit_laps = laps[pit]
    pit_set = set(zip(pit_laps["Driver"], pit_laps["LapNumber"]))

    # Identify potential overtakes
    events = []

    for lap in pos.index[1:]:
        if lap - 1 not in pos.index:
            continue

        before = pos.loc[lap - 1]
        after = pos.loc[lap]

        for i, a in enumerate(pos.columns):
            for b in pos.columns[i + 1:]:

                if pd.isna(before[a]) or pd.isna(before[b]) or pd.isna(after[a]) or pd.isna(after[b]):
                    continue

                if before[a] > before[b] and after[a] < after[b]:
                    winner, loser = a, b

                elif before[b] > before[a] and after[b] < after[a]:
                    winner, loser = b, a

                else:
                    continue

                if (winner, lap) in pit_set or (loser, lap) in pit_set:
                    continue

                events.append({"LapNumber": int(lap), "GainedAhead": winner, "FellBehind": loser, "NewPosition": int(after[winner]), "PositionsGained": int(before[winner] - after[winner])})

    # Select interesting overtakes
    highlights = pd.DataFrame(events, columns=[
        "LapNumber", "GainedAhead", "FellBehind",
        "NewPosition", "PositionsGained"
    ])

    last_lap = pos.index.max()

    highlights["Category"] = np.select(
        [
            highlights["NewPosition"] == 1,
            highlights["NewPosition"] <= 3,
            (highlights["LapNumber"] >= 0.75 * last_lap) & (highlights["NewPosition"] <= 10),
            (highlights["PositionsGained"] >= 2) & (highlights["NewPosition"] <= 10)
        ],
        ["Lead change", "Podium battle", "Late-race battle", "Big position gain"],
        default="Other"
    )

    highlights = highlights[
        (highlights["Category"] != "Other") &
        (highlights["LapNumber"] > 1)
    ].copy()

    highlights = highlights.sort_values(["LapNumber", "NewPosition"])

    highlights["Headline"] = (
        highlights["Category"] + "! " +
        highlights["GainedAhead"].map(driver_names).fillna(highlights["GainedAhead"]) + " moves ahead of " +
        highlights["FellBehind"].map(driver_names).fillna(highlights["FellBehind"])
    )

    return highlights.reset_index(drop=True)


# Shared animation design from telemetry_animation.ipynb (AI-assisted styling).
BACKGROUND = "#101014"
GRID = "#303038"
WHITE = "#FFFFFF"
MUTED = "#AAAAAA"
RED = "#E5484D"
BLUE = "#36A3FF"


def lap_profile(session, driver, lap_number, lap_time, distance):
    """Interpolate measured elapsed time and coordinates at common lap distances."""
    tel = session.get_driver(driver).get_lap(int(lap_number)).telemetry
    tel = tel.dropna(subset=["Time", "RelativeDistance", "X", "Y"]).sort_values("Time")
    tel = tel.drop_duplicates("Time")
    if len(tel) < 2:
        raise ValueError("Not enough telemetry")
    times = tel["Time"].dt.total_seconds().to_numpy(dtype=float)
    progress = tel["RelativeDistance"].to_numpy(dtype=float)
    # Require almost complete telemetry, not extrapolation across missing sections.
    if (not np.isfinite(times).all() or not np.isfinite(progress).all()
            or not np.isfinite(tel[["X", "Y"]].to_numpy(dtype=float)).all()
            or abs(times[0]) > 2 or abs(times[-1] - lap_time) > 2
            or abs(progress[0]) > .02 or abs(progress[-1] - 1) > .02
            or (np.diff(progress) < -0.002).any()):
        raise ValueError("Incomplete lap telemetry")
    progress = np.maximum.accumulate(np.clip(progress, 0, 1))
    keep = np.r_[True, np.diff(progress) > 0]
    progress, times = progress[keep], times[keep]
    xy = tel[["X", "Y"]].to_numpy(dtype=float)[keep]
    if len(progress) < 2 or np.diff(progress).max() > .02:
        raise ValueError("Large gap in lap telemetry")
    # Use official timing at the start/finish only; interior timing is measured.
    inside = (progress > 0) & (progress < 1) & (times > 0) & (times < lap_time)
    p = np.r_[0, progress[inside], 1]
    t = np.r_[0, times[inside], lap_time]
    if len(p) < 3 or np.diff(p).max() > .02 or (np.diff(t) <= 0).any():
        raise ValueError("Invalid lap timing")
    return dict(time=np.interp(distance, p, t),
                x=np.interp(distance, progress, xy[:, 0]),
                y=np.interp(distance, progress, xy[:, 1]))


def average_lap_profile(session, laps, laps_per_driver=4):
    """Sample eligible laps evenly over each driver's race; average measured profiles."""
    distance = np.linspace(0, 1, 501)
    samples = []
    for _, group in laps.groupby("Driver"):
        group = group.sort_values("LapNumber")
        n = len(group) if laps_per_driver is None else min(laps_per_driver, len(group))
        samples.append(group.iloc[np.linspace(0, len(group)-1, n).round().astype(int)])
    if not samples:
        raise ValueError("No eligible race laps")
    sample = pd.concat(samples)
    profiles, used = [], []
    for row in sample.itertuples(index=False):
        try:
            profile = lap_profile(session, row.Driver, row.LapNumber, row.Seconds, distance)
        except Exception:
            # Some historical laps have no usable telemetry; report coverage below.
            continue
        profiles.append(profile)
        used.append(row.Driver)
    if len(profiles) < 3 or len(set(used)) < 2:
        raise ValueError("Not enough complete telemetry for a race-average reference")
    average = {k: np.mean([p[k] for p in profiles], axis=0) for k in ("time", "x", "y")}
    return dict(distance=distance, **average, n_laps=len(profiles),
                n_drivers=len(set(used)), attempted=len(sample), eligible=len(laps))


def section_comparison(info, data, driver_name):
    # Match corners to the fastest lap, using the original spatial matching idea.
    corners = info.corners.sort_values("Distance")
    distance = data["distance"]
    if corners.empty:
        raise ValueError("No corner data for this circuit")
    fast, mean = data["fast"], data["mean"]
    # Approximate circuit length from the fastest lap's original distance data.
    length = data["lap_distance"]
    indices, labels, coords = [0], ["Start"], []
    for row in corners.itertuples(index=False):
        expected = row.Distance / length
        nearby = np.flatnonzero(np.abs(distance - expected) <= .015)
        nearby = nearby[(nearby > indices[-1]) & (nearby < len(distance)-1)]
        if not len(nearby):
            raise ValueError("A corner could not be matched to telemetry")
        index = nearby[np.argmin((fast["x"][nearby]-row.X)**2 + (fast["y"][nearby]-row.Y)**2)]
        indices.append(index)
        number = getattr(row, "Number", len(indices)-1)
        letter = getattr(row, "Letter", "")
        labels.append(f"T{number}{letter if pd.notna(letter) else ''}")
        coords.append((row.X, row.Y))
    indices.append(len(distance)-1)
    labels.append("Finish")
    coords.append((fast["x"][-1], fast["y"][-1]))
    t1, t2 = fast["time"][indices], mean["time"][indices]
    delta = np.diff(t1) - np.diff(t2)
    sections = pd.DataFrame({"Section": [f"{a} → {b}" for a,b in zip(labels, labels[1:])],
                             "Delta": delta, "CumulativeDelta": t1[1:]-t2[1:],
                             "MessageTime": np.maximum(t1[1:], t2[1:]),
                             "X": [p[0] for p in coords], "Y": [p[1] for p in coords]})
    sections["Winner"] = np.where(delta <= 0, driver_name, "Race average")
    sections["Message"] = [f"{w} gained {abs(d):.3f}s in {s}" if abs(d) >= .0005
                           else f"No time difference in {s}" for w,d,s in zip(sections.Winner, delta, sections.Section)]
    return sections


def _message_box(track, x, y, text, color):
    # Same perpendicular offset and styling as the original notebook.
    k = ((track["X"]-x)**2 + (track["Y"]-y)**2).to_numpy().argmin()
    before, after = (k-1) % len(track), (k+1) % len(track)
    dx = track["X"].iloc[after] - track["X"].iloc[before]
    dy = track["Y"].iloc[after] - track["Y"].iloc[before]
    length = np.hypot(dx, dy)
    ax, ay = (-dy/length*150, -dx/length*150) if length else (120, -90)
    return dict(x=x, y=y, xref="x", yref="y", text=text, showarrow=True,
                arrowhead=2, arrowwidth=2, arrowcolor=color, ax=ax, ay=ay,
                bgcolor="#202027", bordercolor=color, borderwidth=1.5,
                borderpad=8, font=dict(size=12, color=WHITE))


def render_telemetry(track, names, year, circuit, mode, clock, xy, gap_x, gap_y,
                     completed, gap_title, gap_x_title, annotations, fps):
    # Both modes share the layout, colours, messages and playback controls.
    fig = make_subplots(rows=2, cols=1, row_heights=[.70, .30], vertical_spacing=.10)
    fig.add_trace(go.Scatter(x=track["X"], y=track["Y"], mode="lines", name="Circuit",
                             line=dict(color="#666674", width=5), hoverinfo="skip"), row=1, col=1)
    for (x,y), name, marker in zip(xy, names, [dict(symbol="diamond", color=RED, size=14),
                                               dict(symbol="circle", color=BLUE, size=11)]):
        fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", name=name,
                                 marker=marker, hoverinfo="skip"), row=1, col=1)
    def gap_trace(n):
        # Negative gap favours the red driver, positive gap favours the blue driver.
        colors = np.where(gap_y[:n] < 0, RED, np.where(gap_y[:n] > 0, BLUE, WHITE))
        return go.Scatter(x=gap_x[:n], y=gap_y[:n], mode="lines+markers",
                          line=dict(color=WHITE, width=3), marker=dict(color=colors, size=5),
                          name="Gap", hoverinfo="skip")
    fig.add_trace(gap_trace(int(completed[0])), row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED, opacity=.6, row=2, col=1)
    fig.update_layout(title=dict(text=f"<b>F1 / LAP TELEMETRY</b><br><span style='font-size:14px;color:{MUTED}'>{year} {circuit} | <span style='color:{RED}'>{names[0]}</span> vs <span style='color:{BLUE}'>{names[1]}</span><br>{mode} · Playback 2× speed</span>",
                                  font=dict(size=23, color=WHITE), x=.04, y=.97, xanchor="left", yanchor="top"),
                      template="plotly_dark", paper_bgcolor=BACKGROUND, plot_bgcolor=BACKGROUND,
                      font=dict(family="Arial", color=WHITE, size=13), width=750, height=950,
                      margin=dict(l=70,r=40,t=125,b=120), showlegend=False, hovermode=False)
    x_pad = (track["X"].max()-track["X"].min())*.30
    y_pad = (track["Y"].max()-track["Y"].min())*.30
    fig.update_xaxes(visible=False, range=[track["X"].min()-x_pad,track["X"].max()+x_pad], row=1,col=1)
    fig.update_yaxes(visible=False, range=[track["Y"].min()-y_pad,track["Y"].max()+y_pad],
                     scaleanchor="x",scaleratio=1,row=1,col=1)
    limit = max(.1, np.max(np.abs(gap_y))*1.2)
    fig.update_xaxes(title_text=gap_x_title, range=[gap_x[0],gap_x[-1]], showgrid=False,
                     tickfont=dict(color=MUTED), row=2,col=1)
    fig.update_yaxes(title_text=gap_title, range=[-limit,limit],gridcolor=GRID,zeroline=False,
                     tickfont=dict(color=MUTED),row=2,col=1)
    frames = []
    for i, t in enumerate(clock):
        cars = [go.Scatter(x=[x[i]], y=[y[i]]) for x,y in xy]
        frames.append(go.Frame(name=str(i), data=cars+[gap_trace(int(completed[i]))],
                               traces=[1,2,3],layout=go.Layout(annotations=annotations[i])))
    fig.frames = frames
    # Keep the simulation time grid unchanged, but halve wall-clock playback duration.
    fig.update_layout(updatemenus=[dict(type="buttons",direction="left",showactive=False,
        x=.5,xanchor="center",y=-.13,yanchor="top",bgcolor="#202027",bordercolor=GRID,
        font=dict(color=WHITE,size=13), buttons=[
            dict(label="▶ Play (2×)",method="animate",args=[None,dict(frame=dict(duration=500/fps,redraw=True),transition=dict(duration=0),fromcurrent=True)]),
            dict(label="Ⅱ Pause",method="animate",args=[[None],dict(frame=dict(duration=0,redraw=True),transition=dict(duration=0),mode="immediate")])])])
    return fig


def render_average_lap(session, data, driver, year, circuit, fps=12):
    if fps <= 0:
        raise ValueError("fps must be positive")
    info = session.get_circuit_info()
    driver_name = session.drivers_df.set_index("Driver")["LastName"].get(driver, driver)
    sections = section_comparison(info, data, driver_name)
    fast, mean = data["fast"], data["mean"]
    end = max(fast["time"][-1], mean["time"][-1])
    clock = np.r_[np.arange(0,end,1/fps),end]
    xy = [(np.interp(clock,p["time"],p["x"]), np.interp(clock,p["time"],p["y"])) for p in [fast,mean]]
    completed = np.searchsorted(sections["MessageTime"], clock, side="right")
    boxes = [_message_box(info.track,r.X,r.Y,
                         f"<span style='font-size:10px;color:{MUTED}'>SECTION {i+1:02d}</span><br><b>{r.Message}</b>",
                         RED if r.Delta <= 0 else BLUE) for i,r in enumerate(sections.itertuples(index=False))]
    annotations = [[boxes[n-1]] if n else [] for n in completed]
    return render_telemetry(info.track,[driver_name,"Race average"],year,circuit,
        f"Fastest lap vs. empirical mean ({mean['n_laps']} laps, {mean['n_drivers']} drivers)",
        clock,xy,np.arange(len(sections)+1),np.r_[0,sections["CumulativeDelta"]],completed+1,
        "TIME GAP (s)","COMPLETED SECTIONS",annotations,fps)


def telemetry_viz_2drivers_2modes(year, circuit, driver1, driver2, fps=20, lap_number=None):
    # Original session-clock replay; add the live signed progress gap underneath.
    if fps <= 0:
        raise ValueError("fps must be positive")
    session = tif1.get_session(year,circuit,"Race")
    track = session.get_circuit_info().track
    names = session.drivers_df.set_index("Driver")["LastName"].to_dict()
    time_col = "Time" if lap_number is None else "SessionTime"
    telemetry_data = []
    for driver in [driver1,driver2]:
        d = session.get_driver(driver)
        tel = d.get_fastest_lap_tel() if lap_number is None else d.get_lap(lap_number).telemetry
        tel = tel.dropna(subset=[time_col,"X","Y","RelativeDistance"]).sort_values(time_col).drop_duplicates(time_col)
        if len(tel)<2:
            raise ValueError(f"Not enough telemetry for {driver}")
        time = tel[time_col].dt.total_seconds().to_numpy()
        if lap_number is None:
            time = time-time[0]
        telemetry_data.append((tel,time))
    start = max(t[0] for _,t in telemetry_data)
    end = min(t[-1] for _,t in telemetry_data) if lap_number is not None else max(t[-1] for _,t in telemetry_data)
    if end<=start:
        raise ValueError("The selected laps do not overlap in race time")
    crossing = None
    if lap_number is not None:
        check = np.arange(start,end,.1)
        p1,p2 = [np.interp(check,t,tel["RelativeDistance"]) for tel,t in telemetry_data]
        diff = p1-p2
        if len(diff) and diff[0]<0 and (diff>=0).any():
            crossing = check[np.flatnonzero(diff>=0)[0]]
            start,end = max(start,crossing-10), min(end,crossing+10)
    clock = np.r_[np.arange(start,end,1/fps),end]
    xy = [(np.interp(clock,t,tel["X"]),np.interp(clock,t,tel["Y"])) for tel,t in telemetry_data]
    p1,p2 = [np.interp(clock,t,tel["RelativeDistance"]) for tel,t in telemetry_data]
    gap = 100*(p2-p1)  # percentage points of lap progress, not physical separation
    annotations = [[] for _ in clock]
    if crossing is not None:
        i = min(np.searchsorted(clock,crossing),len(clock)-1)
        box = _message_box(track,xy[0][0][i],xy[0][1][i],
                           f"<span style='font-size:10px;color:{MUTED}'>APPROXIMATE CROSSING</span><br><b>{names.get(driver1,driver1)} moves ahead of {names.get(driver2,driver2)}</b>",RED)
        annotations = [[box] if t>=crossing else [] for t in clock]
    mode = f"Lap {lap_number} / Race Replay" if lap_number is not None else "Fastest laps"
    return render_telemetry(track,[names.get(driver1,driver1),names.get(driver2,driver2)],year,circuit,mode,
                            clock,xy,clock-(crossing if crossing is not None else start),gap,np.arange(1,len(clock)+1),
                            "PROGRESS GAP (pp)","SECONDS FROM CROSSING" if crossing is not None else "ELAPSED TIME (s)",annotations,fps)
