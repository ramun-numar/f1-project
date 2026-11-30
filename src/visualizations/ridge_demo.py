import numpy as np
import plotly.graph_objects as go
import streamlit as st

import ui
from sklearn.linear_model import LinearRegression, Ridge


ALPHAS = [0.0] + [float(value) for value in np.logspace(-3, 6, 91)]
ALPHA_KEY = "methodology_ridge_alpha"


def fit_demo(alpha):
    # use fixed teaching data so moving the slider only changes regularisation
    recent_form = np.array([0.10, 0.22, 0.34, 0.48, 0.60, 0.76, 0.90])
    x = (recent_form - recent_form.mean()) / recent_form.std()
    y = 0.5 + 0.22 * x + np.array([0.06, -0.04, 0.04, -0.08, 0.01, -0.03, 0.04])

    # the separate examples illustrate a gentler underlying relationship
    unseen_x = np.linspace(-1.8, 1.8, 13)
    unseen_y = (
        0.5 + 0.12 * unseen_x
        + 0.012 * np.sin(np.linspace(-np.pi, np.pi, 13))
    )

    ordinary = LinearRegression().fit(x.reshape(-1, 1), y)
    model = (
        LinearRegression() if alpha == 0 else Ridge(alpha=float(alpha))
    ).fit(x.reshape(-1, 1), y)

    training_predictions = model.predict(x.reshape(-1, 1))
    ordinary_predictions = ordinary.predict(x.reshape(-1, 1))
    grid = np.linspace(-2.1, 2.1, 160)
    slope = float(model.coef_[0])
    ordinary_slope = float(ordinary.coef_[0])
    retained = abs(slope / ordinary_slope)

    return {
        "x": x,
        "y": y,
        "unseen_x": unseen_x,
        "unseen_y": unseen_y,
        "grid": grid,
        "prediction": model.predict(grid.reshape(-1, 1)),
        "ordinary_prediction": ordinary.predict(grid.reshape(-1, 1)),
        "training_predictions": training_predictions,
        "slope": slope,
        "ordinary_slope": ordinary_slope,
        "intercept": float(model.intercept_),
        "retained": float(np.clip(retained, 0, 1)),
        "training_mse": float(np.mean((training_predictions - y) ** 2)),
        "unseen_mse": float(np.mean((model.predict(unseen_x.reshape(-1, 1)) - unseen_y) ** 2)),
        "fit_cost": float(np.sum((training_predictions - y) ** 2)),
        "ordinary_fit_cost": float(np.sum((ordinary_predictions - y) ** 2)),
        "penalty": float(alpha * slope**2),
        "ordinary_penalty": float(alpha * ordinary_slope**2),
    }


def alpha_label(value):
    if value == 0:
        return "0 · ordinary regression"
    if value >= 1_000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def _set_alpha(value):
    st.session_state[ALPHA_KEY] = value


def demo_figure(data, show_errors=False):
    fig = go.Figure()
    fig.add_scatter(
        x=data["grid"], y=np.full_like(data["grid"], data["intercept"]),
        mode="lines", name="β₀ · mean-only limit",
        line=dict(color="#89909F", width=1.5, dash="dot"),
        hovertemplate="Mean-only score: %{y:.3f}<extra></extra>",
    )
    fig.add_scatter(
        x=data["grid"], y=data["ordinary_prediction"],
        mode="lines", name="Ordinary regression · α = 0",
        line=dict(color="#AAB1C0", width=2.5, dash="dash"),
        hovertemplate="Ordinary regression: %{y:.3f}<extra></extra>",
    )
    fig.add_scatter(
        x=data["grid"], y=data["prediction"],
        mode="lines", name="Selected model",
        line=dict(color="#FF4B4B", width=4),
        hovertemplate="Selected score: %{y:.3f}<extra></extra>",
    )
    if show_errors:
        errors_x, errors_y = [], []
        for x, observed, predicted in zip(data["x"], data["y"], data["training_predictions"]):
            errors_x.extend([x, x, None])
            errors_y.extend([observed, predicted, None])
        fig.add_scatter(
            x=errors_x, y=errors_y, mode="lines", showlegend=False,
            line=dict(color="rgba(255,75,75,0.45)", width=1.5), hoverinfo="skip",
        )
    fig.add_scatter(
        x=data["unseen_x"], y=data["unseen_y"], mode="markers",
        name="Unseen examples",
        marker=dict(size=9, symbol="circle-open", color="#B5BDCD", line=dict(width=1.5)),
        hovertemplate="Unseen example<br>Input: %{x:.2f}<br>Score: %{y:.3f}<extra></extra>",
    )
    fig.add_scatter(
        x=data["x"], y=data["y"], mode="markers", name="Training examples",
        marker=dict(size=11, color="#27DDB5", line=dict(color="#0B0B10", width=1.5)),
        hovertemplate="Training example<br>Input: %{x:.2f}<br>Score: %{y:.3f}<extra></extra>",
    )
    fig.update_layout(
        template="plotly_dark", height=440,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=15, r=15, t=20, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.23, x=0, font=dict(size=11)),
        font=dict(color="#E8EAF0", size=12),
        xaxis_title="Recent form · standardised and centred",
        yaxis_title="Finishing score · lower is better",
    )
    fig.update_xaxes(range=[-2.1, 2.1], gridcolor="rgba(160,170,190,0.12)", zeroline=False)
    fig.update_yaxes(range=[0, 1], gridcolor="rgba(160,170,190,0.12)", zeroline=False)
    return fig


def render_ridge_demo():
    with st.container(border=True):
        st.subheader("Move α. Watch the line change.")
        st.markdown(
            "The **green dots** are a small training sample. The **hollow dots** "
            "are separate examples the model never fits. Start at zero, then "
            "increase the penalty."
        )
        presets = st.columns(3)
        for column, label, value in [
            (presets[0], "Ordinary regression", 0.0),
            (presets[1], "Some shrinkage", 10.0),
            (presets[2], "Almost flat", 1_000_000.0),
        ]:
            column.button(
                label, key=f"ridge_preset_{value}", width="stretch",
                on_click=_set_alpha, args=(value,),
            )

        alpha = st.select_slider(
            "Regularisation strength · α", options=ALPHAS,
            format_func=alpha_label, key=ALPHA_KEY,
        )
        st.caption(
            "Logarithmic spacing from 0.001 to 1,000,000, plus a separate zero "
            "for ordinary regression. These values belong to this teaching example."
        )
        show_errors = st.checkbox("Show the training errors", key="ridge_demo_errors")
        data = fit_demo(alpha)
        chart, explanation = st.columns([3, 1], gap="large")
        with chart:
            st.plotly_chart(
                demo_figure(data, show_errors), width="stretch",
                config={"displayModeBar": False}, key="ridge_demo_chart",
            )
        with explanation:
            st.markdown("**The fitted line**")
            st.latex(rf"\hat{{y}} = {data['intercept']:.3f} {data['slope']:+.6f}\,x")
            st.metric("Slope · β₁", f"{data['slope']:.4g}")
            st.progress(data["retained"], text=f"{data['retained']:.1%} of the original slope remains")
            if alpha == 0:
                st.markdown("**No penalty.** The selected line is exactly the ordinary regression line.")
            elif data["retained"] < 0.01:
                st.markdown("**Almost no slope.** Predictions are nearly constant at β₀ = 0.500.")
            else:
                st.markdown("**A smaller slope.** The line reacts less strongly to differences in the input.")

        training, unseen = st.columns(2)
        training.metric("Training error · MSE", f"{data['training_mse']:.4f}")
        unseen.metric("Unseen-example error · MSE", f"{data['unseen_mse']:.4f}")
        st.caption(
            "Constructed teaching data, not historical F1 results. MSE here is "
            "mean squared score error; our race evaluation uses position MAE. "
            "Moving this slider changes only the illustration."
        )

        with st.expander("What is the model minimising at this α?"):
            ordinary_total = data["ordinary_fit_cost"] + data["ordinary_penalty"]
            ridge_total = data["fit_cost"] + data["penalty"]
            st.markdown(
                "Compare both lines under the **same selected α**. Ridge can "
                "accept more training error if the smaller coefficient saves "
                "enough penalty."
            )
            ui.show_table({
                "": ["Training squared error", "Penalty · αβ₁²", "Squared error + penalty"],
                "Ordinary regression line": [
                    f"{data['ordinary_fit_cost']:.4f}",
                    f"{data['ordinary_penalty']:.4f}", f"{ordinary_total:.4f}",
                ],
                "Selected line": [
                    f"{data['fit_cost']:.4f}", f"{data['penalty']:.4f}", f"{ridge_total:.4f}",
                ],
            })
