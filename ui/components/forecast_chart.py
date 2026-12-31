"""Forecast range chart component."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from ui.formatting import price_text


def render_forecast_chart(
    prediction: dict,
    ticker: str,
    observed: dict[int, float] | None = None,
) -> None:
    """Usual price range for every available period, against the current price.

    ``observed`` maps horizon_days → actual price (populated once the
    prediction horizon has passed and accuracy has been evaluated).
    """
    names = ("short_forecast", "long_forecast", "extended_forecast")
    forecasts = [prediction[n] for n in names if prediction.get(n)]
    current = prediction.get("current_price", 0)
    labels = [f"{f['horizon_days']} days" for f in forecasts]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=[f["high"] - f["low"] for f in forecasts], base=[f["low"] for f in forecasts],
        name="Usual range", marker_color="#42a5f5", width=0.35,
        customdata=[[price_text(f["low"]), price_text(f["high"])] for f in forecasts],
        hovertemplate="%{x}: %{customdata[0]} to %{customdata[1]}<extra></extra>",
    ))
    for f, label in zip(forecasts, labels):
        for value, side in ((f["low"], "top"), (f["high"], "bottom")):
            fig.add_annotation(x=label, y=value, text=price_text(value), showarrow=False,
                               yanchor=side, yshift=-4 if side == "top" else 4)
    fig.add_hline(y=current, line_dash="dash", line_color="#78909c",
                  annotation_text=f"Now {price_text(current)}", annotation_position="top left")

    # Observed (actual) prices — shown as markers when available
    if observed:
        obs_x, obs_y = [], []
        for forecast, label in zip(forecasts, labels):
            h = forecast["horizon_days"]
            if h in observed:
                obs_x.append(label)
                obs_y.append(observed[h])

        if obs_x:
            fig.add_trace(go.Scatter(
                x=obs_x,
                y=obs_y,
                mode="markers+text",
                name="Observed",
                marker=dict(symbol="diamond", size=14, color="#FF5722",
                            line=dict(color="white", width=1.5)),
                text=[price_text(v) for v in obs_y],
                textposition="top center",
                textfont=dict(color="#FF5722", size=12),
            ))

    fig.update_layout(
        title=f"{ticker}: usual price range",
        yaxis_title="Price ($)",
        height=380,
        margin=dict(l=0, r=0, t=40, b=0),
        bargap=0.4,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)
