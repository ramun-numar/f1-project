"""
Corner heatmap: where on the track is qualifying time won and lost?

FINISHED VERSION (written by Claude so the heatmap can be shown now).
Araav is building the same thing step by step in corner_heatmap.py; this
file doubles as the answer key. Step 1 below is Araav's code.

Method (no model, pure measurement):
  1. load every driver's fastest qualifying lap            (load_fastest_laps)
  2. put all laps on a shared 10 m grid                    (times_on_grid)
  3. time per 10 m piece vs the fastest lap = "heat"      (time_loss_along_lap)
  4. add the spread up per corner zone                     (loss_per_corner)
  5. draw: heat-coloured track + ranked bar chart          (corner_heatmap_fig)

Two views:
  - field spread (driver=None): how much the median top-10 lap loses to the
    best top-10 lap at each point -> "where laps are won and lost"
  - one driver: how much that driver loses to the best top-10 lap at each point

Quick check:  cd src && python3 -m visualizations.corner_heatmap_finished
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tif1
from plotly.subplots import make_subplots

# blue (time gained) → dark (no difference) → red → yellow (time lost), like a heat camera
DIVERGING_SCALE = [[0.0, "#5695E8"], [0.3, "#24406E"], [0.5, "#1B1B24"],
                   [0.65, "#7A1016"], [0.8, "#D2231C"], [0.9, "#F2542D"], [1.0, "#FFD166"]]


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: load the laps  (Araav's code)
# ─────────────────────────────────────────────────────────────────────────────
def load_fastest_laps(year, event_name):
    session = tif1.get_session(year, event_name, 'Qualifying')
    laps = {}

    for driver in session.drivers_df["Driver"]:
        try:
            tel = session.get_driver(driver).get_fastest_lap_tel()
            # inside the try: some laps come back empty, without these columns
            tel = tel[["Distance", "Time", "X", "Y"]].copy()
        except Exception:
            continue
        if len(tel) < 50:  # not a real lap
            continue
        tel["Time"] = tel["Time"].dt.total_seconds()
        laps[driver] = tel
    return laps


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: shared distance grid
# ─────────────────────────────────────────────────────────────────────────────
def times_on_grid(laps, reference, step=10):
    """Table of each driver's time at every `step` metres (rows = metres, columns = drivers).

    Each car's distance sensor drifts a little (one lap reads 4224 m, another
    4254 m on the same track), so "3700 m" would be a different spot for each
    driver. We first stretch every lap to the reference lap's length, so a
    given marker is the same physical place for everyone.
    """
    ref = laps[reference]
    length = ref["Distance"].max()
    grid = np.arange(0, length, step)

    # a fine copy of the reference line (1 m spacing) to match positions against
    fine = np.arange(0, length, 1.0)
    fx = np.interp(fine, ref["Distance"], ref["X"])
    fy = np.interp(fine, ref["Distance"], ref["Y"])

    times = {}
    for driver, tel in laps.items():
        # first guess: stretch the lap to the reference length
        guess = tel["Distance"].to_numpy() / tel["Distance"].max() * length
        # then correct it: each sample's distance = closest point of the
        # reference line, searched only within ±150 m of the guess (so a
        # nearby part of the track, e.g. the other side of a hairpin, can't match)
        aligned = np.empty_like(guess)
        for i, (gx, gy, g) in enumerate(zip(tel["X"].to_numpy(), tel["Y"].to_numpy(), guess)):
            lo, hi = int(max(g - 150, 0)), int(min(g + 150, len(fine) - 1)) + 1
            aligned[i] = fine[lo + np.argmin((fx[lo:hi] - gx) ** 2 + (fy[lo:hi] - gy) ** 2)]
        aligned = np.maximum.accumulate(aligned)        # never go backwards
        keep = np.concatenate([[True], np.diff(aligned) > 0])
        # read the driver's time at each marker off the line between samples
        times[driver] = np.interp(grid, aligned[keep], tel["Time"].to_numpy()[keep])
    return pd.DataFrame(times, index=grid)


def track_shape(laps, grid, reference):
    """X/Y position of every grid marker, taken from the reference driver's lap."""
    tel = laps[reference]
    return np.interp(grid, tel["Distance"], tel["X"]), np.interp(grid, tel["Distance"], tel["Y"])


def corner_positions(corners, x, y, grid):
    """Where each corner sits on our grid: the closest point of the reference lap.

    (tif1's own corner distances come from a different lap, so they don't
    line up exactly with ours.)
    """
    out = corners.copy()
    out["Distance"] = [grid[np.argmin((x - cx) ** 2 + (y - cy) ** 2)]
                       for cx, cy in zip(corners["X"], corners["Y"])]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: time lost along the lap
# ─────────────────────────────────────────────────────────────────────────────
def time_loss_along_lap(grid_times, reference, driver=None, smooth=21):
    """Seconds lost per grid piece compared with the fastest lap (`reference`).

    driver=None -> the median of the field; else that driver.
    The telemetry only has a sample every ~20-30 m, so single 10 m pieces are
    noisy; we smooth with a weighted (bell-shaped) average over `smooth`
    pieces (~200 m), which keeps corners sharp but removes the speckle. Comparing with one fixed
    lap (not "the best driver in each piece") lets the noise cancel out
    instead of piling up.
    """
    pieces = grid_times.diff().iloc[1:]   # time to cover each 10 m piece
    others = pieces.drop(columns=reference)
    compared = others.median(axis=1) if driver is None else pieces[driver]
    loss = (compared - pieces[reference]).rolling(smooth, center=True, min_periods=1,
                                                    win_type="gaussian").mean(std=smooth / 4)
    return loss.reindex(grid_times.index).fillna(0)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: time lost per corner
# ─────────────────────────────────────────────────────────────────────────────
def corner_zones(corners, lap_end):
    """Each corner 'owns' the track from halfway after the previous corner to
    halfway before the next one, so its braking zone and exit are included."""
    corners = corners.sort_values("Distance").reset_index(drop=True)
    d = corners["Distance"].to_numpy()
    edges = np.concatenate([[0], (d[:-1] + d[1:]) / 2, [lap_end]])
    labels = corners["Number"].astype(str) + corners["Letter"].fillna("").astype(str)
    return pd.DataFrame({"corner": "T" + labels, "start": edges[:-1], "end": edges[1:],
                         "X": corners["X"], "Y": corners["Y"]})


def loss_per_corner(grid_times, zones, reference, driver=None):
    """Seconds lost to the fastest lap in each corner zone.

    Uses each driver's total time *through the zone* (time at zone end minus
    time at zone start). Negative = faster than the fastest lap there.
    Because every zone is compared with the same lap, the zones add up to
    the real lap-time gap (a built-in correctness check).
    """
    grid = grid_times.index.to_numpy()
    rows = []
    for _, z in zones.iterrows():
        end = min(z["end"], grid[-1])
        zone_time = grid_times.apply(lambda col: np.interp(end, grid, col) - np.interp(z["start"], grid, col))
        gaps = zone_time - zone_time[reference]
        loss = gaps.drop(reference).median() if driver is None else gaps[driver]
        rows.append({**z.to_dict(), "loss": float(loss), "best_driver": zone_time.idxmin()})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Everything in one call (what the page uses)
# ─────────────────────────────────────────────────────────────────────────────
def fastest_field(laps, field, driver=None):
    """Keep the `field` fastest laps (plus `driver`, if chosen).

    Qualifying mixes Q1/Q2/Q3 laps, sometimes in different weather; comparing
    only the fastest laps keeps the heat about driving, not conditions.
    """
    order = sorted(laps, key=lambda d: laps[d]["Time"].max())
    keep = order[:field] + ([driver] if driver and driver not in order[:field] else [])
    return {d: laps[d] for d in keep}


def corner_heatmap_data(year, event_name, driver=None, field=10, step=10):
    all_laps = load_fastest_laps(year, event_name)
    if len(all_laps) < 3:
        raise ValueError("Not enough qualifying laps for this event.")
    laps = fastest_field(all_laps, field, driver)
    reference = min(laps, key=lambda d: laps[d]["Time"].max())  # the fastest lap: the benchmark
    if driver == reference:
        driver = None  # the fastest lap can't lose time to itself -> show the field
    grid_times = times_on_grid(laps, reference, step)
    grid = grid_times.index.to_numpy()
    x, y = track_shape(laps, grid, reference)
    info = tif1.get_session(year, event_name, "Qualifying").get_circuit_info()
    zones = corner_zones(corner_positions(info.corners, x, y, grid), grid[-1])
    return {
        "x": x, "y": y, "rotation": info.rotation,
        "distance": grid_times.index.to_numpy(),
        "loss": time_loss_along_lap(grid_times, reference, driver).to_numpy(),
        "corners": loss_per_corner(grid_times, zones, reference, driver),
        "driver": driver,
        "drivers": list(all_laps),      # everyone with a lap, qualifying order
        "field": list(laps),            # the laps that were compared
        "fastest": reference,
        "lap_times": {d: float(t["Time"].max()) for d, t in all_laps.items()},
    }


def _rotate(x, y, degrees):
    """Rotate so the map matches the usual TV orientation."""
    a = np.deg2rad(degrees)
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: the figure
# ─────────────────────────────────────────────────────────────────────────────
def corner_heatmap_fig(data, title="", top_n=3, height=560):
    x, y = _rotate(data["x"], data["y"], data["rotation"])
    corners = data["corners"]
    cx, cy = _rotate(corners["X"].to_numpy(), corners["Y"].to_numpy(), data["rotation"])
    corners = corners.assign(cx=cx, cy=cy)

    ms_per_100m = data["loss"] * 1000 * 10  # seconds per 10 m → milliseconds per 100 m
    # symmetric scale so "no difference" sits in the middle (dark)
    cmax = float(np.nanpercentile(np.abs(ms_per_100m), 97)) or 1.0
    who = data["driver"] or "Typical top-10 lap"

    fig = make_subplots(rows=1, cols=2, column_widths=[0.64, 0.36], horizontal_spacing=0.09,
                        subplot_titles=("", f"Per corner vs. {data['fastest']} (s)"))

    # track: wide dark base, then the heat on top as tightly packed dots
    fig.add_trace(go.Scatter(x=np.append(x, x[0]), y=np.append(y, y[0]), mode="lines",
                             line=dict(color="#2A2A35", width=22), hoverinfo="skip", showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", showlegend=False,
        marker=dict(size=11, color=ms_per_100m, colorscale=DIVERGING_SCALE, cmin=-cmax, cmax=cmax,
                    colorbar=dict(title=dict(text="ms / 100 m", side="top", font=dict(size=11)),
                                  x=0.585, y=0.45, len=0.7, thickness=12, outlinewidth=0,
                                  tickvals=[-cmax * 0.8, 0, cmax * 0.8],
                                  ticktext=["gained", "0", "lost"])),
        customdata=np.column_stack([data["distance"], ms_per_100m]),
        hovertemplate="%{customdata[0]:.0f} m into the lap<br>%{customdata[1]:+.0f} ms per 100 m<extra></extra>",
    ), 1, 1)

    # start/finish marker
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers+text", text=["START"], textposition="top center",
                             marker=dict(symbol="line-ns", size=18, line=dict(width=3, color="#FFFFFF")),
                             textfont=dict(color="#FFFFFF", size=10), hoverinfo="skip", showlegend=False), 1, 1)

    # corner numbers, and call-outs for the most expensive corners
    fig.add_trace(go.Scatter(x=corners["cx"], y=corners["cy"], mode="text", text=corners["corner"],
                             textfont=dict(color="#8A8A95", size=10), hoverinfo="skip", showlegend=False), 1, 1)
    worst = corners.loc[corners["loss"] > 0].nlargest(top_n, "loss")
    for rank, (_, c) in enumerate(worst.iterrows(), start=1):
        fig.add_annotation(x=c["cx"], y=c["cy"], xref="x", yref="y", ax=48 if rank % 2 else -48, ay=-42,
                           text=f"<b>#{rank} {c['corner']}</b><br>+{c['loss']:.3f} s",
                           showarrow=True, arrowcolor="#FFD166", arrowwidth=1.5,
                           font=dict(color="#FFFFFF", size=12), bgcolor="rgba(16,16,20,0.85)",
                           bordercolor="#FFD166", borderpad=4)

    # every corner, ranked: lost time in heat colours, gained time in blue
    ranked = corners.sort_values("loss")
    limit = float(corners["loss"].abs().max()) or 1.0
    fig.add_trace(go.Bar(
        x=ranked["loss"], y=ranked["corner"], orientation="h", showlegend=False,
        marker=dict(color=ranked["loss"], colorscale=DIVERGING_SCALE, cmin=-limit, cmax=limit),
        text=[f"{v:+.3f}" for v in ranked["loss"]], textposition="outside",
        customdata=ranked["best_driver"],
        hovertemplate="%{y}: %{x:+.3f} s<br>quickest here: %{customdata}<extra></extra>",
    ), 1, 2)

    total = corners["loss"].sum()
    subtitle = (f"{who} vs. the fastest lap ({data['fastest']}) · "
                f"{'lost' if total >= 0 else 'gained'} {abs(total):.3f} s over the lap")
    fig.update_layout(
        title=dict(text=f"{title}<br><span style='font-size:13px;color:#AAAAAA'>{subtitle}</span>",
                   x=0, font=dict(size=18)),
        height=height, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=80, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        xaxis2=dict(showgrid=False, zeroline=True, zerolinecolor="#555", range=[-limit * 1.45, limit * 1.45]),
        yaxis2=dict(showgrid=False, tickfont=dict(size=10)),
    )
    return fig


if __name__ == "__main__":
    data = corner_heatmap_data(2026, "Mexico City Grand Prix")
    print(len(data["drivers"]), "drivers, fastest lap:", data["fastest"])
    print(data["corners"].nlargest(5, "loss")[["corner", "loss", "best_driver"]].to_string(index=False))
    corner_heatmap_fig(data, "Mexico City GP 2026 · where qualifying time is won and lost").show()
