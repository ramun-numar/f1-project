"""Compact track-only view of the existing corner heatmap."""
import plotly.graph_objects as go

from visualizations.corner_heatmap_finished import corner_heatmap_data, corner_heatmap_fig


def header_heatmap_fig(year, event_name, height=260, show_corners=True):
    data = corner_heatmap_data(year, event_name)
    full = corner_heatmap_fig(data, top_n=0, height=height)

    # keep only the track subplot, without its annotations or bar chart
    fig = go.Figure([
        trace for trace in full.data
        if trace.xaxis == "x" and trace.mode != "markers+text"
    ])
    if not show_corners:
        fig.data = tuple(trace for trace in fig.data if trace.mode != "text")

    # fit the same heat colours into the smaller header space
    fig.update_traces(line_width=10, selector=dict(mode="lines"))
    fig.update_traces(marker_size=5, marker_showscale=False, selector=dict(mode="markers"))
    fig.update_layout(
        height=height, template="plotly_dark", showlegend=False,
        margin=dict(l=5, r=5, t=15, b=5),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, scaleanchor="x", fixedrange=True),
    )
    return fig
