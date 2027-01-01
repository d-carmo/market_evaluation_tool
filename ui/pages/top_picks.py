"""Top picks tab: best-ranked stocks per horizon, with their track record."""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from ui.api_client import APIClient
from ui.components.reasons import main_reasons, rank_change, render_reasons, shared_theme
from ui.components.trade_block import render_trade_block
from ui.formatting import price_text

logger = logging.getLogger(__name__)

_VERDICTS = {
    "proven": (st.success, "✅ **Proven:** picks reliably beat an S&P 500 fund in testing, even after trading costs."),
    "weak": (st.warning, "Picks did better than an S&P 500 fund in testing, but not reliably: it could be "
                         "luck once trading costs are counted. Treat them as ideas to look into, not as "
                         "proven. The fund is the safer default."),
    "none": (st.error, "Picks did not beat an S&P 500 fund after trading costs in testing. Simply holding the fund "
                       "would have done as well."),
}


def _signed(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:+.{digits}f}%"


def _table(rows: list[dict], compared: bool) -> pd.DataFrame:
    return pd.DataFrame([{
        "Rank": r["rank"],
        "Change": rank_change(r["rank"], r["previous_rank"], compared),
        "Ticker": r["ticker"],
        "Main reasons": main_reasons(r["reasons"]),
        "Price": price_text(r["price"]),
        "Normal swing": "—" if r["typical_move"] is None else f"±{r['typical_move'] * 100:.1f}%",
        "Past 6 months": _signed(r["momentum_6m"], 0),
        "Last earnings surprise": "—" if r["earnings_surprise"] is None
                                  else f"{r['earnings_surprise']:+.0f}%",
        "Next earnings": "—" if r["earnings_in_days"] is None
                         else f"in {r['earnings_in_days']:.0f} days",
        "On your list": "Yes" if r["in_watchlist"] else "",
    } for r in rows])


def _render_horizon(data: dict) -> None:
    tested, live = data["tested"], data["live"]
    show, text = _VERDICTS[tested["verdict"]]
    show(text)

    cols = st.columns(4)
    cols[0].metric("Average gain of picks", _signed(tested["picks_return"], 2),
                   delta=f"{tested['edge'] * 100:+.2f} pts vs S&P 500",
                   help=f"An S&P 500 fund made {_signed(tested['index_return'], 2)} over the same days. Per {data['horizon_days']}-day period, before costs of about "
                        f"{tested['cost'] * 100:.1f}%. 95% range of the difference: "
                        f"{tested['edge_low'] * 100:+.2f} to {tested['edge_high'] * 100:+.2f} points.")
    cols[1].metric("Picks that gained", f"{tested['picks_up'] * 100:.0f}%",
                   delta=f"{tested['average_up'] * 100:.0f}% of all stocks did", delta_color="off")
    cols[2].metric("Bad period (1 in 20)", _signed(tested["bad_period"]),
                   help="The picks together lost at least this much in the worst 5% of periods.")
    cols[3].metric("Years ahead of S&P 500", f"{tested['years_ahead']} of {tested['years']}")
    st.caption(f"**S&P 500** means a low-cost index fund (SPY), dividends included, bought and sold on the same "
               f"days. The picks swing more than the fund, so part of any lead is pay for extra risk: "
               f"against stocks that swing as much as they do, the lead is {tested['fair_edge'] * 100:+.2f} points.")
    st.caption(f"Tested on {tested['n_stocks']} stocks since {tested['test_from'][:4]}, always "
               "ranking with a model trained only on earlier data and buying at the next "
               "market open. The ranking averages five models, and the test covers every possible "
               "start day, so one lucky model or weekday cannot flatter it. A company only counts from the "
               "day it joined the S&P 500. Companies that have since left are missing, which still "
               "flatters the results somewhat.")

    picks = [r for r in data["suggestions"] if r["is_pick"]]
    st.subheader(f"Best ranked for the next {data['horizon_days']} days")
    compared = data["compared_with"]
    st.dataframe(_table(picks, bool(compared)), use_container_width=True, hide_index=True)
    theme = shared_theme(picks)
    if theme:
        st.caption(f"⚠️ **Most picks share the same reasons:** {theme}. They will tend to rise and fall together.")
    render_reasons(picks, str(data["horizon_days"]))
    updated = f"Re-evaluated {data['generated_at'][:16].replace('T', ' ')} UTC, like after every price update."
    if compared:
        updated += f" **Change** is against the ranking of {compared[:10]}."
        if data["dropped"]:
            updated += f" No longer a pick: {', '.join(data['dropped'])}."
    st.caption(updated)
    st.caption(f"Top {len(picks)} of {data['n_ranked']} S&P 500 stocks, using prices of {data['bar_at'][:10]}. "
               "The record above is for buying all of them in equal parts, not any single one.")

    _render_headlines(picks, data["news_until"])

    mine = [r for r in data["suggestions"] if r["in_watchlist"]]
    if mine:
        with st.expander(f"How your {len(mine)} stocks rank"):
            st.dataframe(_table(mine, bool(compared)), use_container_width=True, hide_index=True)
            st.caption("Stocks outside the S&P 500 show the rank they would have had. They are "
                       "never picks, because the test does not cover them.")

    st.subheader("Live results")
    if live["n"]:
        c1, c2, c3 = st.columns(3)
        c1.metric("Picks scored", live["n"])
        c2.metric("Average gain", _signed(live["picks_return"], 2),
                  delta=f"{(live['picks_return'] - live['index_return']) * 100:+.2f} pts vs S&P 500")
        c3.metric("Picks that gained", f"{live['picks_up'] * 100:.0f}%")
    else:
        st.caption(f"No results yet. The first picks are scored about {data['horizon_days']} days "
                   "after they were made.")


def _render_headlines(picks: list[dict], news_until: str | None) -> None:
    rows = [{"Date": h["published"], "Ticker": p["ticker"], "Headline": h["headline"],
             "Source": h["source"], "Link": h["url"]} for p in picks for h in p["headlines"]]
    with st.expander(f"Headlines about these picks, last 7 days ({len(rows)})"):
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                         column_config={"Link": st.column_config.LinkColumn(display_text="Open")})
        elif news_until is None:
            st.caption("No headlines collected yet.")
        else:
            st.caption("No headlines mention these companies.")
        st.caption(f"Collected up to {news_until or 'never'}. Update with "
                   "`python scripts/collect_news.py`. For background only: headlines did not "
                   "improve the ranking in testing, so they do not affect it.")


def _render_crypto(client: APIClient) -> None:
    st.subheader("Crypto outlook")
    report = client.strategies()
    coins = [c for c in ((report or {}).get("crypto") or {}).get("coins", []) if c.get("ranges")]
    if not coins:
        st.caption("No crypto outlook yet. It appears after the next update.")
        return
    st.info("**No reliable up or down call.** Since 2019 the crypto model has not reliably beaten "
            "simply saying \"up\" or \"down\" every time, so no direction is shown.")
    table = []
    for c in coins:
        above = c["vs_average"]
        row = {"Coin": c["ticker"].removesuffix("-USD"), "Price": price_text(c["price"]),
               "Trend": "—" if above is None else "Up" if above > 0 else "Down",
               "vs 200-day average": _signed(above, 0), "Past 30 days": _signed(c["month"], 0)}
        for r in c["ranges"]:
            row[f"Usual range, {r['days']} days"] = f"{_signed(r['low'], 0)} to {_signed(r['high'], 0)}"
        table.append(row)
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
    st.caption(f"**Usual range:** about 4 in 5 moves end inside it, given how much the coin moves now. It "
               f"shows risk, not a forecast. **Trend** describes the past: Up means above the 200-day "
               f"average. Prices of {report['generated_at'][:16].replace('T', ' ')} UTC. "
               "More under Strategies, Crypto.")


def render(client: APIClient) -> None:
    left, right = st.columns([4, 1])
    left.header("Top picks")
    if right.button("Update now", use_container_width=True):
        try:
            client.refresh_suggestions()
            st.info("Update started. New picks appear in a few minutes.")
        except Exception as exc:
            logger.error("Suggestion refresh failed: %s", exc)
            st.error("The update could not be started.")
    try:
        render_trade_block(client.trade_blocks())
    except Exception as exc:
        logger.error("Cannot load trade blocks: %s", exc)
        st.error("Cannot load the trade block.")
    st.divider()

    st.subheader("Top 20 by period")
    try:
        sets = client.suggestions()
    except Exception as exc:
        logger.error("Cannot load suggestions: %s", exc)
        st.error("Cannot load suggestions.")
        return

    if sets:
        for tab, data in zip(st.tabs([f"{s['horizon_days']} days" for s in sets]), sets):
            with tab:
                _render_horizon(data)
    else:
        st.info("No suggestions yet. The first update runs shortly after the API starts.")

    st.divider()
    try:
        _render_crypto(client)
    except Exception as exc:
        logger.error("Cannot load crypto outlook: %s", exc)
        st.error("Cannot load the crypto outlook.")
    st.caption("A statistical ranking for research, not financial advice.")
