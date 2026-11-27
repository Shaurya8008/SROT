"""Offline figures for the Delhi winter atlas."""

import plotly.graph_objects as go

INK = "#173d38"
TEAL = "#086952"
CLAY = "#ae442b"
PALETTE = ["#b9daca", "#7ab8a2", "#e8d695", "#e9a65b", "#c36440", "#843e3d"]
PAPER = "rgba(0,0,0,0)"
UNIT = "µg/m³"


def frame(fig, height):
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font={"color": INK, "family": "Arial", "size": 12},
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        hoverlabel={"bgcolor": "#ffffff"},
        legend={"orientation": "h", "y": -0.16},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#dbded3", zeroline=False)
    return fig


def timeline(series, selected_day):
    fig = go.Figure()
    colors = [TEAL, CLAY, "#685988", "#4a708e"]
    for i, (name, values) in enumerate(series.items()):
        fig.add_scatter(
            x=values.index,
            y=values,
            name=name,
            mode="lines",
            line={"color": colors[i], "width": 2, "dash": "dot" if i >= 2 else "solid"},
            hovertemplate="%{y:.1f} µg/m³<extra>%{fullData.name}</extra>",
        )
    fig.add_vline(x=selected_day, line_color="#76877c", line_dash="dot", line_width=1)
    fig.update_layout(hovermode="x unified")
    frame(fig, 252)
    fig.update_yaxes(title_text="PM2.5 · µg/m³", rangemode="tozero")
    return fig
