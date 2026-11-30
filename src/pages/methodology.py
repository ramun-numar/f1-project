from pathlib import Path

import streamlit as st

from visualizations.ridge_demo import render_ridge_demo
from visualizations.baseline_comparison import (
    BLOCK_LENGTH,
    N_BOOTSTRAPS,
    compare_baselines,
)

st.set_page_config(layout="wide")


@st.cache_data(show_spinner=False)
def baseline_results(csv_bytes):
    return compare_baselines(csv_bytes)


st.markdown(
    """
    <style>
    .methodology-kicker {
        color: #FF6666; font-size: .78rem; font-weight: 700;
        letter-spacing: .14em; margin: .2rem 0 .7rem;
    }
    .methodology-lead {
        color: #B8BBC8; font-size: 1.14rem; line-height: 1.65;
        max-width: 850px; margin-bottom: 1.2rem;
    }
    .methodology-nav {
        display: flex; flex-wrap: wrap; gap: .55rem 1.15rem;
        padding: 1rem 0 1.5rem;
    }
    .methodology-nav a {
        color: #D4D6E1; text-decoration: none; font-size: .9rem;
        border-bottom: 1px solid #383A48; padding-bottom: .2rem;
    }
    .methodology-nav a:hover {color: #FF6666; border-color: #FF6666;}
    </style>
    <div class="methodology-kicker">THE MODEL BEHIND THE FORECAST</div>
    """,
    unsafe_allow_html=True,
)

st.title("How Our Predictions Were Made")
st.markdown(
    """
    <div class="methodology-lead">
    Our core model is Ridge regression: a linear model that learns from racing
    history while keeping its weights under control. Here is the idea,
    why it suits our data, and how its scores become a championship forecast.
    </div>
    <nav class="methodology-nav">
        <a href="#goal">The task</a>
        <a href="#ridge">Try Ridge</a>
        <a href="#features">Our data</a>
        <a href="#evaluation">Baselines &amp; testing</a>
        <a href="#model-choice">Our modelling journey</a>
        <a href="#simulation">Season simulations</a>
        <a href="#learnings">Lessons learned</a>
    </nav>
    """,
    unsafe_allow_html=True,
)

for column, heading, description in zip(
    st.columns(3),
    ["Ridge is the engine", "Two prediction times", "2,000 possible seasons"],
    [
        "Historical features become a finishing score for each driver.",
        "Pre uses history. Post adds the current qualifying session.",
        "Race scores and random variation become championship probabilities.",
    ],
):
    with column, st.container(border=True):
        st.markdown(f"**{heading}**")
        st.caption(description)


st.header("1. What are we trying to predict?", anchor="goal")
st.markdown(
    """
    We begin with one question: **in what order will the drivers finish?**

    Ridge estimates a finishing score for each driver. A lower score means a
    better expected result. We sort those scores to get a predicted race order.
    Later, we use predictions for the remaining races to simulate the championship.

    - **Pre-qualifying:** uses earlier driver and team results, experience and circuit information
    - **Post-qualifying:** adds results and selected time gaps from the current qualifying session
    - **Championship:** uses pre-qualifying scores because future qualifying results are unknown

    The score we train on is the finishing position relative to the field size:
    """
)
st.latex(r"y = \frac{\text{finishing position} - 1}{\text{field size} - 1}")
st.caption(
    "In a field of 21, P1 becomes 0, P11 becomes 0.5 and P21 becomes 1. "
    "This keeps the target comparable when field sizes change."
)


st.divider()
st.header("2. Ridge as our core model", anchor="ridge")
st.subheader("Start with ordinary linear regression")
st.markdown(
    """
    Imagine predicting a driver's next result using just their recent form.
    Ordinary linear regression fits a straight line through the historical
    observations. With several inputs, it uses the same idea: add up each
    feature multiplied by a learned weight.
    """
)
st.latex(r"\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_p x_p")
st.markdown(
    """
    **The x values are the inputs; the β values are the weights.** For example,
    recent driver form, team form and circuit experience each contribute to
    the predicted score. β₀ is the intercept: the prediction when all prepared
    inputs are zero.

    Ordinary least squares chooses the weights that minimise the **sum of
    squared prediction errors on the training data**.

    That gives the best training fit among these linear models. A good fit
    to the training data does not automatically mean good predictions for
    the next race. A small or noisy sample can suggest a stronger relationship
    than will hold in new data. Ridge addresses this by penalising large weights.
    """
)

st.subheader("Ridge changes what counts as a good fit")
ordinary_column, ridge_column = st.columns(2)
with ordinary_column, st.container(border=True):
    st.markdown("**Ordinary regression**")
    st.latex(r"\min_{\beta_0,\boldsymbol{\beta}}\;\sum_i(y_i-\hat{y}_i)^2")
    st.caption("Choose the smallest training error.")
with ridge_column, st.container(border=True):
    st.markdown("**Ridge regression**")
    st.latex(r"\min_{\beta_0,\boldsymbol{\beta}}\;\sum_i(y_i-\hat{y}_i)^2 + \alpha\sum_j\beta_j^2")
    st.caption("Balance training error against the size of the weights.")

st.markdown(
    """
    The extra term is a penalty on the **squared coefficients**. Large weights
    become expensive. Ridge may accept a slightly worse training fit if it
    can achieve that fit with smaller weights.

    **α controls how much that penalty matters.** At α = 0, we get ordinary
    least squares. Increasing α pulls the slopes towards zero, so predictions
    respond less strongly to the inputs.
    """
)

render_ridge_demo()

st.markdown(
    "The unseen-example error checks performance on examples the model did not fit. "
    "We want this error to be small, but Ridge minimises training error plus "
    "the penalty. For real future races, the error is unknown at prediction "
    "time, so we use historical validation to choose alpha."
)

st.markdown(
    """
    **What should you notice?** Some shrinkage improves the fit to the unseen
    examples in this constructed dataset, even though the training fit gets
    worse. Pushing α too far makes the line almost flat and loses useful
    information.

    This trade-off is often called **bias versus variance**: we accept a more
    restrained fit in the hope that it changes less when the training sample
    changes. Whether that improves future predictions must be checked on later data.
    """
)

with st.expander("Nerd corner: why the line approaches β₀"):
    st.markdown("For one centred input, the Ridge slope has a particularly simple form:")
    st.latex(
        r"\hat{\beta}_1(\alpha) = "
        r"\frac{\sum_i x_i(y_i-\bar{y})}{\sum_i x_i^2+\alpha},"
        r"\qquad \hat{\beta}_0=\bar{y}"
    )
    st.markdown(
        """
        Increasing α enlarges the denominator. The slope approaches zero and
        the prediction approaches the mean of the training targets. At finite
        α, Ridge generally shrinks a coefficient without making it exactly zero.
        """
    )

st.markdown(
    """
    Strong overlap between input features is called (imperfect) **multicollinearity**.
    With ordinary linear regression, this can make the estimated coefficients
    unstable: several combinations of weights produce almost the same fit,
    and small changes in the training data can lead to large changes in those weights.

    For example, the model might assign a large positive weight to three-race
    form and a large negative weight to five-race form. Their effects mostly
    cancel while the two features remain similar, but predictions become
    sensitive to small differences between them.

    **For centred inputs and targets, Ridge stabilizes this calculation by
    adding α to the diagonal of the matrix used to estimate the coefficients:**
    """
)

st.latex(
    r"\hat{\boldsymbol{\beta}}_{\mathrm{Ridge}}"
    r"=(X^\top X+\alpha I)^{-1}X^\top y"
)

st.markdown(
    """
    Here, **X** contains the input features, **y** contains the target values,
    and **I** is the identity matrix.

    Adding α makes the coefficient calculation more stable when features
    overlap. The weights are adjusted together: one individual weight can
    sometimes increase even while the overall size of the weights decreases.

    **Ridge does not remove multicollinearity. It reduces its effect on the
    estimated weights.** It also discourages the model from adjusting its
    coefficients too strongly to explain noisy historical results.

    The trade-off is deliberate: a slightly worse fit to the training data
    can produce more stable predictions on unseen races. That makes Ridge
    a sensible candidate for our data, while chronological validation tells
    us whether it actually improves predictions.
    """
)

with st.expander("A small example: two features telling almost the same story"):
    st.markdown(
        """
        Suppose two recent-form features are nearly equal. These illustrative
        weights make the issue visible:

        | Weight | A fragile fit | A restrained fit |
        |---|---:|---:|
        | Three-race form | +4.0 | +0.1 |
        | Five-race form | −3.8 | +0.1 |

        When both inputs are 0.5, each fit adds **0.1** to the intercept.
        But when the first input rises to 0.6 and the second stays at 0.5,
        the first fit's contribution jumps to **0.5**; the second reaches **0.11**.

        The large opposing weights mostly cancel until the inputs differ.
        Ridge penalises those large weights much more strongly.
        """
    )

st.subheader("Why this is a good fit for our F1 data")

st.markdown(
    """
    Ridge is especially useful when **many inputs contain overlapping
    information**, the data are noisy, and there is limited independent
    information for estimating all the weights. That describes several parts
    of our problem:

    - **Our rolling averages overlap.** A driver's last 3, 5, 10 and 20 races
      share observations. They are related signals, not four independent measurements
    - **Driver and team features overlap.** A good car improves both the team's
      results and its drivers' recent form. Separating those signals can be difficult
    - **Race outcomes contain noise.** Strategy, incidents, retirements and changing
      conditions can make an individual result unrepresentative of underlying performance
    - **Driver rows share race conditions.** Thousands of driver-race rows do not
      represent thousands of independent race weekends
    """
)

st.info(
    "Ridge is a plausible modelling choice, not a guarantee of accuracy. "
    "It still uses squared errors, can be affected by outliers, and cannot "
    "make an unknown crash predictable. We judge it using chronological tests."
)
st.caption(
    "Further explanation: [StatQuest — Regularization Part 1: Ridge (L2) Regression]"
    "(https://www.youtube.com/watch?v=Q81RR3yKn30) · "
    "[scikit-learn's Ridge guide](https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification)"
)

st.subheader("How we chose alpha with Optuna")

st.markdown("""
Alpha controls how strongly Ridge penalizes large coefficients.
To find a suitable balance between fitting the data and keeping the
weights restrained, we used **Optuna to optimize alpha**.

We ran **40 trials each for the pre- and post-qualifying models**,
searching between **1 and 10,000 on a logarithmic scale**. This lets the
search explore different orders of magnitude, rather than focusing
mostly on large values.

Optuna's **TPE sampler uses Bayesian optimization**: it begins with
random trials, then uses the results to estimate which alpha values
look promising. These estimates are updated as more trials finish,
guiding the next choices.

For each candidate, we evaluated Ridge on races from **2019–2024**,
training only on earlier races within the preceding ten years.
We selected the alpha with the **lowest average race MAE**:

- **Pre-qualifying: α ≈ 7294.52**
- **Post-qualifying: α ≈ 163.31**

We then evaluated these settings separately on **2025**, which was
not included in the alpha search. The selected values are saved for
reuse: **Optuna chooses alpha, while Ridge learns the feature weights
during training.**
""")


st.divider()
st.header("3. What information goes into Ridge?", anchor="features")
st.markdown(
    """
    We use [F1DB](https://github.com/f1db/f1db) race results, qualifying results,
    circuits, the calendar and standings. Race and driver IDs connect the tables.
    **One training row represents one driver in one race.** We check for duplicate
    driver entries and accidental duplication when joining tables.

    | Input group | What it tells the model |
    |---|---|
    | Driver form | Recent finishing and qualifying results over 3, 5, 10 and 20 races |
    | Team form | Recent team results and retirement rates |
    | Consistency | Variation in a driver's recent finishing results |
    | Experience | Earlier races and appearances at the circuit |
    | Circuit | Length, turns, scheduled laps, street or permanent circuit |
    | Driver, team and circuit identity | Encoded categories that let the model learn differences between groups |
    | Current qualifying · post only | Qualifying position and selected time-gap features |

    **Only earlier results can enter a historical feature.** Before race 6,
    a five-race average may use races 1–5, never the result of race 6 itself.
    """
)

with st.expander("Nerd corner: preventing leakage and preparing the inputs"):
    st.code(
        '''# build recent form from earlier race entries only
driver_form = (
    data.groupby("driverId")["finish_fraction"]
    .transform(lambda values: values.shift(1).rolling(5, min_periods=1).mean())
)''',
        language="python",
    )
    st.markdown(
        """
        `shift(1)` moves the current result to the next observation before
        the average is calculated. We also keep the history in chronological order.

        Before Ridge is fitted, a pipeline:

        1. Fills missing numerical values with training-data medians and adds missing-value indicators
        2. Standardises the numerical columns using the training data
        3. One-hot encodes driver, team and circuit categories

        Scaling matters because Ridge penalises coefficient size. A variable
        measured in metres should not get different treatment simply because
        its numbers are larger than the same quantity measured in kilometres.
        Category columns remain one-hot indicators.

        All preprocessing is fitted on the training data before it is applied
        to the target race. Non-starters such as DNS and DNQ have no valid race
        target and are excluded from fitting and error scoring. Retirements
        remain part of the recorded outcomes.
        """
    )


st.divider()
st.header("4. What does Ridge have to beat?", anchor="evaluation")
st.markdown(
    """
    A complicated prediction is only useful if it improves on a reasonable
    simple rule. We use a different **baseline** for each prediction time.
    """
)
pre, post = st.columns(2)
with pre, st.container(border=True):
    st.subheader("Pre: recent form")
    st.markdown(
        """
        **Predict that recent form continues.**

        1. Take each driver's normalised finish scores from their preceding five race entries
        2. Average the valid scores in that window
        3. Rank the drivers from the lowest average to the highest
        """
    )
with post, st.container(border=True):
    st.subheader("Post: qualifying order")
    st.markdown(
        """
        **Predict that the qualifying order is the finishing order.**

        Rank the available participants by qualifying position, placing missing
        qualifying positions last. Equal values use the same independent
        driver-ID tie-break as the model.

        This is a strong reference: qualifying already tells us a lot about
        the current driver-car combination at that particular circuit.
        """
    )

st.markdown(
    """
    **A pre-baseline example** · These are illustrative recent-form scores:

    | Driver | Average normalised finish | Baseline prediction |
    |---|---:|---:|
    | Verstappen | 0.16 | P1 |
    | Leclerc | 0.18 | P2 |
    | Norris | 0.20 | P3 |

    Ridge must show that combining more information and learning its weights
    improves on this simple recent-form ranking.
    """
)

st.subheader("Test on the next race, not a random mix of the past")
st.markdown(
    """
    We use **walk-forward evaluation**. Before each test race, we fit a fresh
    model on earlier races within the preceding ten years, limited by the
    available history. We then predict that race and move forward.

    Our main race metric is **MAE in finishing positions**, after ranking the
    scores. An MAE of 3 means an average error of three places; it does not
    mean every prediction is within three places.
    """
)
st.latex(r"\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat{p}_i-p_i|")
st.markdown(
    """
    For predicted positions **1, 3, 2** and actual positions **2, 1, 3**, the
    errors are **1, 2, 1**. The MAE is **1.33 places**. We calculate this within
    each race, then give each race equal weight in the average.

    **Training and evaluation measure different things.** During training,
    Ridge fits the normalised finishing scores using squared errors plus
    the coefficient penalty. To evaluate it, we turn the scores into a
    finishing order and measure how many places the predictions are wrong
    using MAE. Optuna tries different alpha values and compares their
    walk-forward position MAE to choose the setting.

    **How to interpret these results:** Alpha was selected using races from
    2019–2024. Our historical evaluation over 2020–2026 therefore includes
    races that also influenced this choice, so it is not a fully independent
    test—even though each model was trained only on earlier races.

    The archive shows historical reconstructions, not predictions published
    before those races.
    """
)


st.subheader("Does Ridge reliably beat the baseline?")
evaluation_path = (
    Path(__file__).resolve().parents[2] / "data" / "evaluation" / "race_mae.csv"
)
results = []

if evaluation_path.exists():
    try:
        results, counts, _ = baseline_results(evaluation_path.read_bytes())
    except (ValueError, KeyError) as error:
        st.warning(f"The saved evaluation needs checking: {error}")
    else:
        if not results:
            st.info("No evaluation races from 2025–2026 have been saved yet.")
else:
    st.info("Run the historical race evaluation to show this comparison.")

if results:
    n = sum(counts.values())
    seasons = ", ".join(f"{year}: {count} races" for year, count in counts.items())
    st.markdown(
        f"We compare Ridge with its matching baseline on the **same {n} races "
        f"from 2025–2026** ({seasons}). These races were outside the "
        "2019–2024 alpha search. Each race receives equal weight."
    )

    labels = {"pre": "Pre-qualifying", "post": "Post-qualifying"}
    rows = [
        "| Model | Ridge MAE | Baseline MAE | Gain in places | Adjusted 97.5% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in results:
        rows.append(
            f"| {labels[result['mode']]} | {result['model_mae']:.3f} | "
            f"{result['baseline_mae']:.3f} | {result['gain']:+.3f} | "
            f"[{result['adjusted_low']:+.3f}, {result['adjusted_high']:+.3f}] |"
        )
    st.markdown("\n".join(rows))
    st.caption(
        "Gain = baseline MAE − Ridge MAE: positive means fewer errors with Ridge. "
        "Pre is compared with recent form; post is compared with qualifying order."
    )
    st.caption(
        "We check two comparisons: pre and post. To target a 5% overall risk of "
        "at least one false positive, we allocate 2.5% to each comparison: "
        "1 − 0.05 / 2 = 0.975, giving 97.5% intervals."
    )

    for result in results:
        label = labels[result["mode"]]
        if result["adjusted_low"] > 0:
            reduction = 100 * result["gain"] / result["baseline_mae"]
            st.markdown(
                f"**{label}:** average error was **{reduction:.1f}% lower** than "
                "its baseline. The displayed interval is entirely above zero, "
                "supporting a statistically significant advantage under this "
                "bootstrap comparison."
            )
        elif result["adjusted_high"] < 0:
            st.markdown(f"**{label}:** evidence of a higher average error than its baseline.")
        else:
            st.markdown(
                f"**{label}:** no clear difference from its baseline. The interval "
                "includes zero, so the observed gap is compatible with random "
                "variation. This does not establish that the models are equivalent."
            )

    st.markdown(
        f"""
        **How we use bootstrapping**

        For each race, we compare the model's error with the baseline's error.
        For example, if the baseline is **4 places wrong** and Ridge is
        **3.5 places wrong**, Ridge's gain is **+0.5 places**.

        We then:

        1. Randomly draw from these saved race-error differences, allowing
           repeats. We draw **{BLOCK_LENGTH} neighbouring races together**,
           because their errors may be related. Each season is handled
           separately and keeps its original number of races.

        2. Calculate the **average gain** for this new combination of races.

        3. Repeat this **{N_BOOTSTRAPS:,} times**.

        This gives us many average gains. We sort them and take the middle
        **97.5%**, between the **1.25th and 98.75th percentiles**, to form
        the adjusted confidence interval shown in the table.

        An interval entirely above zero supports an advantage for Ridge.
        An interval containing zero leaves the difference uncertain.

        **The predictions stay the same throughout.**

        Explore the basic idea interactively:
        **[Seeing Theory — The Bootstrap](https://seeing-theory.brown.edu/frequentist-inference/index.html#section3)**.
        """
    )
    st.caption(
        "This is an exploratory historical comparison, not an untouched final test: "
        "2025 results had already been examined during development. There are only "
        "two seasons, and the intervals do not capture all season-wide changes or "
        "uncertainty from model selection. This comparison does not validate "
        "the championship title probabilities."
    )


st.divider()
st.header("5. How we ended up with Ridge", anchor="model-choice")
st.markdown(
    """
    **Ridge and XGBoost Regressor were the two models we investigated in depth.**
    We explored their settings, chronological validation and race-by-race evaluation.
    Ridge gave us a competitive result, a clear mechanism for handling overlapping
    inputs, and a practical model to refit repeatedly.
    """
)

with st.expander("The other models were brief exploratory trials"):
    st.markdown(
        """
        We also briefly tried Linear Regression, Lasso, Elastic Net, Random Forest,
        XGBoost Ranker, Spline Regression and CatBoost. These received short
        exploratory tests, not equally extensive tuning. We set them aside when
        they showed little apparent gain in those experiments or added more
        complexity and abstraction than we wanted for this project.
        """
    )

st.subheader("An early XGBoost result was misleading")
st.markdown(
    """
    At first, XGBoost appeared much better than it really was. The problem
    was in our ranking code: historical rows were already ordered by the
    actual finishing result. `rank(method="first")` broke equal scores using
    that existing order.

    Some configurations produced many identical scores. The tie-breaker then
    supplied a ranking informed by the true result, making those configurations
    look unusually good. The model had not learned that information.
    """
)
with st.expander("The mistake in three rows, and how we corrected it"):
    st.markdown(
        """
        | Existing row order | Driver | Actual finish | Model score | Assigned prediction |
        |---:|---|---:|---:|---:|
        | 1 | Z | 1 | 0.50 | 1 |
        | 2 | A | 2 | 0.50 | 2 |
        | 3 | M | 3 | 0.50 | 3 |

        The scores do not distinguish the drivers, yet the evaluation reports
        a perfect order. An optimiser using this evaluation could favour
        configurations that create ties.

        We corrected the procedure by sorting every target race by driver ID
        before predicting and ranking, then repeated the comparisons. This gives
        ties a reproducible order independent of the recorded finish.
        """
    )
    st.code(
        '''# make ties independent of the recorded finishing order
race = race.sort_values("driverId").copy()
race["predicted_score"] = model.predict(race[columns])
race["predicted_position"] = race["predicted_score"].rank(method="first")''',
        language="python",
    )

with st.expander("Results from the different development stages"):
    st.markdown(
        """
        **Earlier setup with starting-grid information** · Average validation
        MAE over 2019–2024:

        | Model | MAE |
        |---|---:|
        | Linear regression | 3.444 |
        | Random Forest | 3.343 |
        | XGBoost | 3.332 |
        | Ridge | 3.277 |

        **Later pre-qualifying setup** · Average race MAE over 2019–2024:

        | Model | MAE |
        |---|---:|
        | Ridge | 3.652 |
        | XGBoost | 3.693 |
        | Recent-form baseline | 3.985 |

        Compare models within each table, not across tables: the
        information available to the models changed.

        The pre-qualifying advantage over the tested XGBoost configuration is
        small. Random Forest was not re-tested under that final pre setup.
        In a separate 2025 test of the earlier grid-based setup, XGBoost scored
        3.296 and Ridge 3.312. Ridge was a good practical choice for our project,
        not a universal winner over every alternative.
        """
    )


st.header("6. From a score to a race order", anchor="race-predictions")
st.markdown(
    """
    The fitted model gives each participant one score. **Lower scores are ranked
    ahead of higher scores.** Scores are not win probabilities and can fall outside 0–1.

    | Driver | Example score | Predicted position |
    |---|---:|---:|
    | A | 0.18 | P1 |
    | B | 0.24 | P2 |
    | C | 0.39 | P3 |

    Pre and post use the same type of model with different information. When
    both forecasts exist, the change arrow is **pre position minus post position**:
    moving from P7 to P4 is an improvement of three places.

    The models first rank the available participants. Non-starters are then
    excluded from MAE scoring because they have no valid race-finish target.
    """
)


st.divider()
st.header("7. From race scores to championship chances", anchor="simulation")
st.markdown(
    """
    Ridge gives expected performance scores. To explore uncertainty around
    those scores, we simulate **2,000 possible remaining seasons**:

    1. Start with the official championship points at the selected round
    2. Fit the pre-qualifying model and score the remaining races
    3. Add random score deviations, rank the drivers and award race or sprint points
    4. Add those points to the driver and constructor totals and identify the champions
    5. Repeat with new random draws

    Winning 1,200 of 2,000 simulated championships gives an estimated title
    probability of **60%**. Average final points use all simulated seasons.
    """
)
team, event = st.columns(2)
with team, st.container(border=True):
    st.markdown("**One team effect per simulated season**")
    st.markdown(
        "Both teammates receive the same team offset throughout the remaining "
        "events of that simulated season. It represents a team being consistently "
        "stronger or weaker than our expected scores. The next simulated season "
        "draws a new offset."
    )
with event, st.container(border=True):
    st.markdown("**Fresh variation at every event**")
    st.markdown(
        "Each driver also receives a new event deviation for each simulated "
        "race or sprint. This allows individual results to vary around that "
        "season's performance level."
    )

with st.expander("Nerd corner: estimating uncertainty and counting champions"):
    st.markdown(
        """
        The variation scale comes from historical walk-forward **score errors**,
        not directly from position MAE. We subtract each race's mean score error
        first: shifting everyone's score by the same amount changes no ranking.

        Average errors per team and season estimate the persistent component.
        The remaining variance goes to event variation. Both use zero-mean normal
        draws. This is an approximate uncertainty model, not a guarantee of
        calibrated championship probabilities.

        The random score deviations average to zero, but they can still change
        the finishing order and therefore the points. For example, a driver
        who wins half the simulated races and finishes second in the other
        half averages (25 + 18) / 2 = **21.5 points**. That differs from
        always receiving 25 points from a fixed first-place prediction.
        Averaging the random score deviations first would miss these
        changes in finishing order.

        Sprints use the Grand Prix performance scores with fresh deviations and
        their own points table. Completed sprint points are added when needed
        and skipped in the future simulation to avoid double counting.

        Championship points ties use Grand Prix finishing-position countback:
        most wins, then most second places, and so on. If a tie remains unresolved,
        it is reported separately. Title percentages use all simulations as the
        denominator, including unresolved ones.
        """
    )


st.header("8. What these predictions cannot promise", anchor="limitations")
st.markdown(
    """
    - **Lineups stay fixed in the season simulation.** Driver changes, absences and returns are not forecast
    - **Future form uses the observed history.** Simulated results do not become new training data during a simulated season
    - **Sprints and retirements have no separate model.** Retirement effects enter through historical results, features and score errors
    - **Historical scenarios simplify the rules.** They award full-distance points using the 2025-onwards system, without fastest-lap bonus points
    - **The archive is a reconstruction.** Historical race backtests assume the recorded participant list was known; live pre forecasts use the latest available lineup
    - **0% and 100% are simulation results.** They can reflect finite sampling and modelling assumptions, rather than mathematical impossibility or certainty

    The **Champion** banner is different: it checks actual standings and the
    points still available. A simulated title chance of 100% does not by
    itself mean the championship is mathematically secured.

    In the points-evolution chart, the dashed forecast connects current points
    to the average simulated season-end total. Intermediate rounds on that
    segment are not separate race-by-race predictions.
    """
)


st.divider()
st.header("9. What we learned", anchor="learnings")
st.markdown(
    """
    **Check the evaluation before celebrating the model.** The XGBoost tie
    problem taught us to inspect every step between a score and the reported
    metric. An independent tie-break and chronological features matter more
    than an impressive-looking number.

    **A simple baseline can already be strong.** Recent form contains much of
    the signal before qualifying. After qualifying, the baseline also knows
    how the current driver-car combination performed at that circuit. Ridge
    must add useful corrections rather than repeat the same information.

    **Useful features and stable weights can beat extra complexity.** Our
    engineering already summarises form, reliability and experience. Ridge
    combines those signals with a penalty suited to their overlap. Our tests
    support its use here, without proving it is always the best model.
    """
)

with st.expander("Why qualifying is informative — and why we removed the starting grid"):
    st.markdown(
        """
        Qualifying combines information about the driver, car, circuit and
        current weekend. Historical team and driver form can partly repeat that
        signal. Incidents and strategy can still move the race away from it.

        Research gives context:

        - [Weissbock and Mills (2025, preprint)](https://arxiv.org/abs/2507.10966)
          find qualifying to be the strongest indicator among the race-weekend
          session variables they examine
        - [Wesselbaum and Owen (2021), The Value of Pole Position in Formula 1
          History](https://doi.org/10.1111/1467-8462.12401) report an advantage
          associated with pole position after accounting for driver, constructor
          and circuit factors

        Qualifying position and the actual grid are related but different.
        Penalties and pit-lane starts can change where a driver starts. We removed
        the dependency on a manually supplied grid so forecasts could run earlier
        and update automatically. We kept qualifying in the post model and exclude
        it from pre because it is not available at that prediction time.

        That is a timing and workflow decision, not evidence that the actual
        starting grid has no additional predictive value.
        """
    )
