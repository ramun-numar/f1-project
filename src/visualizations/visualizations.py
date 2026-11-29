import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import tif1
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

    data = prediction_data.sort_values("predicted_position").copy()
    names = dd.driver_names()
    data["Driver"] = data["driverId"].map(names).fillna(data["driverId"])
    driver_order = data["Driver"].tolist()

    fig = px.bar(
        data,
        x="predicted_position",
        y="Driver",
        color="constructorId",
        orientation="h",
        hover_data=["predicted_score"],
        category_orders={"Driver": driver_order[::-1]}
    )

    fig = f1_style(
        fig,
        title="PREDICTED RACE RESULTS",
        subtitle="Ridge Regression | Predicted Finishing Order",
        height=850
    )

    fig.update_layout(bargap=0.3)

    fig.update_xaxes(
        title="Predicted finishing position",
        dtick=2
    )

    fig.update_yaxes(title=None)

    fig.update_traces(
        marker_line_width=0,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Predicted position: %{x}<br>"
            "Predicted score: %{customdata[0]:.3f}<br>"
            "<extra></extra>"
        )
    )

    return fig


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
