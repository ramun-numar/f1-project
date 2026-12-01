"""
Reusable UI pieces for the website pages.

A "component" here is just a function that calls st.* — call it inside a
column or container and it draws there.
"""
import pandas as pd
import streamlit as st
from data import dashboard_data as dd

from data import site_data as sd

GREEN, RED, MUTED = "#19B99B", "#E5484D", "#8A8A95"
SIMULATION_NOTE = (
    "Title percentages are the share of simulated seasons won. "
    "0% and 100% are model estimates, not proof of impossibility or certainty."
)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (cached once per server, shared by all pages)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading F1 data…")
def _cached_tables(file_versions):
    return sd.load_site_tables()


def tables():
    # check when each local csv file was last modified
    file_versions = tuple(
        (path.name, path.stat().st_mtime_ns)
        for path in sorted(dd.RAW_DIR.glob("*.csv"))
    )

    # reuse cached tables unless a source file has changed
    return _cached_tables(file_versions)


def data_status(tbl):
    """Keep the latest recorded result visible beside the source download details."""
    status = sd.data_status(tbl)
    result = status["results"]
    st.caption(
        f"Results: {result[0]} · Round {result[1]}"
        if result else "No race results recorded"
    )
    with st.expander("Data status"):
        st.markdown("**Source:** [F1DB](https://github.com/f1db/f1db)")
        downloaded = status["downloaded_at"]
        st.caption(
            f"Last successful download: {downloaded:%d %b %Y, %H:%M} UTC"
            if downloaded is not None else "Last successful download: not recorded yet"
        )
        for field, label in [
            ("results", "Race results"), ("qualifying", "Qualifying"),
            ("drivers", "Driver standings"), ("constructors", "Constructor standings"),
        ]:
            value = status[field]
            st.caption(f"{label}: {value[0]} · Round {value[1]}" if value else f"{label}: unavailable")
        st.caption("A successful download can still contain older results if F1DB has not published new data.")
        
        st.divider()
        st.markdown("**Source:** [tif1](https://github.com/TracingInsights/tif1)")
        st.caption("Telemetry and session timing data.")
        st.caption("Retrieved on demand and cached.")

@st.cache_data(show_spinner=False)
def track_map(year, event_name, height=260, show_corners=True):
    """Cache the compact qualifying heatmap for the page headers."""
    from visualizations.header_heatmap import header_heatmap_fig
    return header_heatmap_fig(year, event_name, height=height, show_corners=show_corners)


def draw_track_map(slot, tbl, race, height=260, before_race_id=None, show_corners=True):
    """Fill `slot` (an st.empty()) with the qualifying heatmap.

    Pages create the slot where the map belongs, but call this at the *end*
    of the script. Streamlit draws elements as the script runs, so everything
    else is already visible while the (possibly slow) map downloads.
    """
    from visualizations.track_map import latest_session_at
    with slot.container():
        try:
            with st.spinner("Loading qualifying heatmap…"):
                source = latest_session_at(tbl, race["circuitId"], before_race_id)
                if source is None:
                    st.caption("No qualifying heatmap available for this circuit.")
                    return
                st.plotly_chart(track_map(*source, height=height, show_corners=show_corners),
                                width="stretch", config={"displayModeBar": False},
                                key=f"map_{race['id']}_{height}")
            st.caption(
                f"Qualifying {source[0]} · Top-10 median vs. fastest lap. "
                "Blue = gained · red/yellow = lost."
            )
        except Exception as error:  # network/tif1 problems shouldn't break the page
            st.caption(f"Qualifying heatmap unavailable ({error.__class__.__name__}).")


# ─────────────────────────────────────────────────────────────────────────────
# Text pieces
# ─────────────────────────────────────────────────────────────────────────────
def section_header(first_word, accent_word, link_page=None, link_label=None):
    """Two-tone heading ("Driver :red[Standings]") with an optional link on the right."""
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    left.subheader(f"{first_word} :red[{accent_word}]")
    if link_page:
        right.page_link(link_page, label=link_label, icon=":material/arrow_forward:")


@st.fragment(run_every="1s")
def countdown(target, label="until lights out"):
    """Live countdown.

    @st.fragment marks a piece of the page that can re-run on its own.
    run_every="1s" re-runs *only this function* every second, so the clock
    ticks without reloading the rest of the page.
    """
    target = pd.to_datetime(target, utc=True)
    phase = sd.race_phase({"start": target})
    state_key = f"_race_clock_{target.isoformat()}"
    previous_phase = st.session_state.get(state_key)
    st.session_state[state_key] = phase
    if previous_phase is not None and previous_phase != phase:
        st.rerun()

    left = target - pd.Timestamp.now(tz="UTC")
    if left.total_seconds() <= 0:
        status = "Race underway / awaiting results" if phase == "race_window" else "Awaiting race results"
        st.markdown(f"### :red[● {status}]")
        st.caption("Based on the scheduled start; live race timing is not available.")
        return
    days, rest = divmod(int(left.total_seconds()), 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    st.markdown(f"### `{days:02d}`d `{hours:02d}`h `{minutes:02d}`m `{seconds:02d}`s")
    st.caption(label)


def banner(kind, name, detail):
    """Orange 'Winner / Favorite' box from the Standings sketches."""
    icon = ":material/emoji_events:" if kind == "Champion" else ":material/star:"
    with st.container(border=True):
        st.markdown(f"#### {icon} :orange[{kind}:] {name}")
        st.caption(detail)


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────
def _evo_text(value):
    if value > 0:
        return f"▲ {value}"
    if value < 0:
        return f"▼ {-value}"
    return "–"


def _evo_color(text):
    if text.startswith("▲"):
        return f"color: {GREEN}"
    if text.startswith("▼"):
        return f"color: {RED}"
    return f"color: {MUTED}"


def _line_table_html(df, name_label="Driver", number_formats=None):
    from html import escape

    frame = pd.DataFrame(df).drop(columns=["id"], errors="ignore").rename(
        columns={"Name": name_label}
    )
    number_formats = number_formats or {}
    columns = [column for column in frame.columns if column != "Logo"]
    logo_column = next(
        (column for column in ["Team", "Const.", "Constructor", name_label, "Driver"] if column in columns),
        None,
    )
    integer_points = "Points" in frame and frame["Points"].dropna().mod(1).eq(0).all()

    def cell_text(column, value):
        if pd.isna(value):
            return "—"
        if column in number_formats:
            return escape(format(value, number_formats[column]))
        if pd.api.types.is_number(value):
            if column == "Points":
                return f"{value:.0f}" if integer_points else f"{value:.1f}"
            return escape(f"{value:g}")
        return escape(str(value))

    headers = []
    for column in columns:
        numeric = pd.api.types.is_numeric_dtype(frame[column])
        classes = "f1-number" if numeric or column in {"Points", "Laps", "Evo"} else ""
        if column == "Pos":
            classes = "f1-position"
        label = {"Pos": "Pos.", "Points": "Points"}.get(column, column)
        headers.append(f'<th scope="col" class="{classes}">{escape(str(label))}</th>')

    rows = []
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            content = cell_text(column, value)
            classes = []
            if pd.api.types.is_numeric_dtype(frame[column]) or column in {"Points", "Laps"}:
                classes.append("f1-number")
            if column == "Pos":
                classes.append("f1-position")
            if column in {name_label, "Driver", "Constructor", "Points"}:
                classes.append("f1-emphasis")

            if column == "Evo":
                classes = ["f1-number", "f1-evo"]
                if pd.notna(value):
                    content = escape(_evo_text(int(value)))
                    classes.append("f1-up" if value > 0 else "f1-down" if value < 0 else "f1-muted")
            elif column == "Title %" and pd.notna(value):
                percentage = min(100.0, max(0.0, float(value)))
                content = (
                    '<div class="f1-chance">'
                    f'<span class="f1-track" role="progressbar" title="Share of simulated seasons won; not a guaranteed outcome" aria-label="Share of simulated seasons won" '
                    f'aria-valuenow="{percentage:g}" aria-valuemin="0" aria-valuemax="100">'
                    f'<span style="width:{percentage:g}%"></span></span>'
                    f'<span class="f1-percentage">{percentage:.0f}%</span></div>'
                )

            # place each constructor logo beside the appropriate name
            if column == logo_column and "Logo" in frame and pd.notna(row["Logo"]):
                image = escape(str(row["Logo"]), quote=True)
                content = f'<div class="f1-identity"><img src="{image}" alt=""><span>{content}</span></div>'

            cells.append(f'<td class="{" ".join(classes)}">{content}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")

    # share the same horizontal separators with explanatory markdown tables
    styles = """
    <style>
    .f1-table-wrap { width:100%; container-type:inline-size; }
    .f1-line-table,
    [data-testid="stMarkdownContainer"] table {
        width:100%; border-collapse:collapse; border:none;
        color:#F5F5F7; background:#0B0B10; font-size:15px;
    }
    .f1-line-table th,
    [data-testid="stMarkdownContainer"] table th {
        padding:12px 10px; text-align:left; color:#8A8A95;
        font-size:12px; font-weight:600; text-transform:uppercase;
        border:none; border-bottom:1px solid #2A2A35;
    }
    .f1-line-table td,
    [data-testid="stMarkdownContainer"] table td {
        padding:10px; border:none; border-bottom:1px solid #2A2A35;
        vertical-align:middle;
    }
    .f1-line-table tbody tr:last-child td,
    [data-testid="stMarkdownContainer"] table tbody tr:last-child td { border-bottom:none; }
    .f1-line-table tbody tr:hover { background:#15151E; }
    .f1-line-table .f1-number { text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
    .f1-line-table .f1-position { width:36px; white-space:nowrap; }
    .f1-line-table .f1-emphasis { font-weight:700; }
    .f1-line-table .f1-evo { width:42px; }
    .f1-line-table .f1-up { color:#19B99B; }
    .f1-line-table .f1-down { color:#E5484D; }
    .f1-line-table .f1-muted { color:#8A8A95; }
    .f1-line-table .f1-identity { display:flex; align-items:center; gap:10px; min-height:28px; }
    .f1-line-table .f1-identity img { width:36px; height:26px; object-fit:contain; flex-shrink:0; }
    .f1-line-table .f1-chance { display:flex; align-items:center; justify-content:flex-end; gap:8px; }
    .f1-line-table .f1-track { display:block; width:56px; height:6px; border-radius:8px; background:#28191D; }
    .f1-line-table .f1-track > span { display:block; height:100%; border-radius:8px; background:#E10600; }
    .f1-line-table .f1-percentage { min-width:32px; text-align:right; font-variant-numeric:tabular-nums; }
    @container (max-width:520px) {
        .f1-line-table { font-size:13px; }
        .f1-line-table th { font-size:11px; padding:10px 5px; }
        .f1-line-table td { padding:9px 5px; }
        .f1-line-table .f1-position { width:26px; }
        .f1-line-table .f1-identity { gap:6px; }
        .f1-line-table .f1-identity img { width:28px; height:23px; }
        .f1-line-table .f1-track { width:30px; }
        .f1-line-table .f1-chance { gap:5px; }
    }
    </style>
    """
    return (
        styles + '<div class="f1-table-wrap"><table class="f1-line-table">'
        + "<thead><tr>" + "".join(headers) + "</tr></thead>"
        + "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def show_table(df, name_label="Driver", height=None, key=None, number_formats=None):
    """Show all rows with horizontal separators and inline constructor logos."""
    st.html(_line_table_html(df, name_label, number_formats))


def standings_card(tbl, season, rnd, kind="driver", key="", title=True, link_page=None, top_n=None,
                   forecast=None, show_evo=True):
    """The 'Driver/Constructor Standings' box with its Forecast toggle.

    Toggle off: official standings, Evo = places gained in the last round.
    Toggle on:  championship-model forecast of the final standings,
                Evo = places the model expects them to gain by season end.
    Pass forecast=True/False to drive it from a page-level toggle instead.
    """
    first, label = ("Driver", "Driver") if kind == "driver" else ("Constructor", "Constructor")
    with st.container(border=True):
        head, toggle_col = st.columns([3, 1], vertical_alignment="center")
        if title:
            head.subheader(f"{first} :red[Standings]")
        if forecast is None:
            # st.toggle returns True/False; `key` must be unique per widget on a page
            forecast = toggle_col.toggle("Forecast", key=f"{key}{kind}_forecast_{season}_{rnd}")

        if forecast:
            df, start = sd.forecast_table(tbl, season, rnd, kind)
            if df.empty:
                st.info("No championship forecast saved for this season yet.")
                return
            st.caption(f"Projected final standings · simulated after round {start}")
            st.caption("Points are simulation averages; Title % is the share of simulated seasons won.")
            if start < rnd:
                st.warning(f"This forecast starts after round {start}; current standings are after round {rnd}.")
        else:
            df = sd.standings_table(tbl, season, rnd, kind)
            if df.empty:
                st.info("No standings for this season.")
                return
            st.caption(f"After round {rnd}")
        
        if not show_evo:
            df = df.drop(columns=["Evo"], errors="ignore")

        show_table(df.head(top_n) if top_n else df, name_label=label, key=f"{key}{kind}_table_{forecast}")
        if forecast:
            st.caption("Simulation estimates, not guaranteed outcomes.")
        if link_page:
            st.page_link(link_page, label="Full standings & charts", icon=":material/arrow_forward:")


def title_probability_card(tbl, season, rnd):
    """'Title Probabilities' box: top 3 drivers | top 3 constructors + the rest."""
    with st.container(border=True):
        st.markdown("**Simulated Title Chances**")
        cols = st.columns(2)
        for col, kind, label in [(cols[0], "driver", "Driver"), (cols[1], "team", "Const.")]:
            probs = sd.title_probabilities(tbl, season, rnd, kind)
            with col:
                st.caption(label)
                if not probs:
                    st.write("No forecast saved.")
                    continue
                for i, (name, pct) in enumerate(probs["top"], start=1):
                    st.markdown(f"{i}. {name} — **{pct:.0f}%**")
                st.markdown(f":gray[Rest — {probs['rest']:.0f}%]")
        if probs:
            st.caption(f"Simulated after round {probs['after_round']}")
        st.caption(SIMULATION_NOTE)


def model_error_card(tbl, race):
    errors = sd.model_errors(tbl, race)

    with st.container(border=True):
        st.markdown("**Model error** · mean absolute position error")

        if not errors:
            st.caption("No historical evaluation saved for this race yet.")
            return

        for model_name, baseline_name in [
            ("Pre-qualifying model", "Recent-form baseline"),
            ("Post-qualifying model", "Qualifying baseline"),
        ]:
            if model_name not in errors:
                continue

            model_column, baseline_column = st.columns(2)

            model_mae = errors[model_name]
            baseline_mae = errors[baseline_name]

            model_column.metric(
                model_name,
                f"{model_mae:.2f}",
                delta=f"{model_mae - baseline_mae:+.2f} vs baseline",
                delta_color="inverse",
            )

            baseline_column.metric(
                baseline_name,
                f"{baseline_mae:.2f}",
            )

        st.caption(
            "Lower MAE is better. Pre uses recent form as its baseline; "
            "post uses qualifying order. Historical reconstructions assume "
            "the participant list was known; non-starters are excluded from scoring."
        )


def show_race_results(df):
    """Use the shared row style for the full race classification."""
    show_table(df, "Driver")
