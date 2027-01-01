"""Trade block: which companies to buy together, for how long, and the expected outcome."""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ui.components.reasons import main_reasons, render_reasons, shared_theme
from ui.formatting import price_text

_VERDICTS = {
    "proven": "✅ Proven: reliably beat an S&P 500 fund in testing, after costs",
    "weak": "Ahead of an S&P 500 fund in testing, not proven",
    "none": "Did not beat an S&P 500 fund after costs in testing",
}


def _pct(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _money(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.0f}"


def _day(value: str) -> str:
    return f"{date.fromisoformat(value[:10]):%a %d %b %Y}"


def _style(block: dict) -> str:
    size = len(block["stocks"])
    if block["per_sector"]:
        return f"Spread: {size} companies, at most {block['per_sector']} per sector"
    return f"Focused: the {size} best ranked"


def _during_trading(block: dict) -> bool:
    """Whether the prices were taken before that day's market close."""
    taken = datetime.fromisoformat(block["generated_at"]).replace(tzinfo=timezone.utc)
    taken = taken.astimezone(ZoneInfo("America/New_York"))
    return taken.date().isoformat() == block["bar_at"][:10] and taken.time() < time(16)


def _warnings(block: dict) -> list[str]:
    stocks, out = block["stocks"], []
    fallen = sum((s["momentum_6m"] or 0) < -0.2 for s in stocks)
    if fallen > len(stocks) / 2:
        out.append(f"{fallen} of {len(stocks)} companies fell more than 20% in the past 6 months, "
                   "so this is largely a single bet on a rebound.")
    sector, count = Counter(s["sector"] for s in stocks).most_common(1)[0]
    if count > len(stocks) / 2:
        out.append(f"{count} of {len(stocks)} companies are in {sector}, so they will tend to "
                   "rise and fall together.")
    reports = [s["ticker"] for s in stocks
               if s["earnings_in_days"] is not None and s["earnings_in_days"] <= block["horizon_days"]]
    if reports:
        out.append(f"Earnings due before the sale: {', '.join(reports)}. Expect larger moves.")
    if _during_trading(block):
        out.append("Prices were taken while the market was open. Update again after the close.")
    return out


def render_trade_block(blocks: list[dict]) -> None:
    suggested = [b for b in blocks if b["recommended"]]
    best = max(suggested, key=lambda b: (b["tested"]["verdict"] == "proven", b["tested"]["edge_low"]), default=None)
    st.subheader("Suggested trade block" if best else "Trade blocks")
    if not blocks:
        st.info("No trade block yet. It appears after the next update.")
        return
    if best is None:
        st.warning("No block was ahead of an S&P 500 fund after costs in testing, so the fund had the better odds. "
                   "They are shown for comparison only.")
    start = best or max(blocks, key=lambda b: b["tested"]["edge_low"])

    periods = sorted({b["horizon_days"] for b in blocks})
    c1, c2, c3 = st.columns([1, 2, 1])
    period = c1.radio("Period", periods, index=periods.index(start["horizon_days"]),
                      format_func=lambda d: f"{d} days", horizontal=True, key="block_period")
    options = {b["name"]: b for b in blocks if b["horizon_days"] == period}
    names = list(options)
    name = c2.radio("Companies", names, format_func=lambda n: _style(options[n]), key="block_style",
                    index=names.index(start["name"]) if start["name"] in names else 0)
    amount = c3.number_input("Amount ($)", min_value=100, value=1000, step=100, key="block_amount")
    block = options[name]
    tested = block["tested"]

    verdict = _VERDICTS[tested["verdict"]]
    odds = (f"It gained in {tested['chance_profit'] * 100:.0f}% of {period}-day periods (S&P 500 fund: "
            f"{tested['chance_profit_index'] * 100:.0f}%) and beat the fund in {tested['chance_beat'] * 100:.0f}%.")
    if tested["verdict"] == "proven":
        st.success(f"{'Suggested block. ' if block['recommended'] else ''}{verdict}. {odds}")
    elif block["recommended"]:
        st.info(f"Best block for {period} days. {verdict}. {odds}")
    else:
        st.warning(f"{verdict}. {odds}")

    how = "" if block["recommended"] else "How the test would trade it: "
    st.markdown(f"{how}**Buy** the amounts below at the next market open after {_day(block['bar_at'])}. "
                f"**Sell** at the close on {_day(block['sell_on'])}, or the next trading day.")

    cols = st.columns(4)
    cols[0].metric("Average outcome", _pct(block["outcome_average"]),
                   delta=_money(block["outcome_average"] * amount),
                   help=f"Tested average per period, after about {tested['cost'] * 100:.1f}% costs.")
    cols[1].metric("Likely range", f"{_pct(block['outcome_low'])} to {_pct(block['outcome_high'])}",
                   help="About 4 in 5 periods end in this range, given how much these stocks "
                        "move now. 1 in 10 is worse, 1 in 10 is better.")
    # Captions, because a metric's delta always draws an arrow
    cols[1].caption(f"{_money(block['outcome_low'] * amount)} to "
                    f"{_money(block['outcome_high'] * amount)}".replace("$", "\\$"))
    cols[2].metric("Chance of a profit", f"{tested['chance_profit'] * 100:.0f}%",
                   help="Share of tested periods with a gain after costs.")
    cols[2].caption(f"{tested['chance_profit_index'] * 100:.0f}% with an S&P 500 fund")
    cols[3].metric("Chance of beating the S&P 500", f"{tested['chance_beat'] * 100:.0f}%",
                   help=f"After costs. 95% range of the average lead: {tested['edge_low'] * 100:+.2f} to "
                        f"{tested['edge_high'] * 100:+.2f} points, before costs. Ahead in "
                        f"{tested['years_ahead']} of {tested['years']} years.")
    cols[3].caption(f"{tested['edge'] * 100:+.2f} pts per period on average, before costs")

    for text in _warnings(block):
        st.caption(f"⚠️ {text}")

    st.dataframe(pd.DataFrame([{
        "Ticker": s["ticker"], "Company": s["name"], "Sector": s["sector"],
        "Main reasons": main_reasons(s["reasons"]),
        "Price": price_text(s["price"]), "Usual move": "—" if s["typical_move"] is None else f"±{s['typical_move'] * 100:.1f}%",
        "Buy for": f"${amount * s['weight']:,.2f}", "Share of total": f"{s['weight'] * 100:.1f}%",
        "Shares": f"{amount * s['weight'] / s['price']:.4g}",
        "Past 6 months": "—" if s["momentum_6m"] is None else f"{s['momentum_6m'] * 100:+.0f}%",
    } for s in block["stocks"]]), use_container_width=True, hide_index=True)
    theme = shared_theme(block["stocks"])
    if theme:
        st.caption(f"**Why these stocks:** mostly {theme}.")
    render_reasons(block["stocks"], "block")
    st.caption(f"Amounts are sized by risk: a stock that usually moves twice as much over {period} days "
               "gets half the money. They do not mean one stock is expected to earn more than another.")
    small = sum(amount * s["weight"] < s["price"] for s in block["stocks"])
    if small:
        st.caption(f"⚠️ {small} of {len(block['stocks'])} amounts buy less than one share. You need a "
                   "broker that sells parts of shares, or a larger total.")

    with st.expander("Compare all blocks"):
        st.dataframe(pd.DataFrame([{
            "Period": f"{b['horizon_days']} days", "Block": b["name"].capitalize(),
            "Average outcome": _pct(b["outcome_average"]),
            "Likely range": f"{_pct(b['outcome_low'])} to {_pct(b['outcome_high'])}",
            "Chance of a profit": f"{b['tested']['chance_profit'] * 100:.0f}%",
            "Lead over S&P 500": f"{b['tested']['edge'] * 100:+.2f} pts",
            "95% range": f"{b['tested']['edge_low'] * 100:+.2f} to {b['tested']['edge_high'] * 100:+.2f}",
            "Test result": _VERDICTS[b["tested"]["verdict"]],
            "Suggested": "Yes" if b["recommended"] else "",
        } for b in blocks]), use_container_width=True, hide_index=True)

    live = block["live"]
    if live["n"]:
        st.caption(f"Live so far: {live['n']} finished blocks averaged {_pct(live['picks_return'])} "
                   f"before costs, against {_pct(live['index_return'])} for an S&P 500 fund.")
    else:
        st.caption(f"No live results yet. The first arrive about {period} days after the block "
                   "was made. The outcome describes the whole block, not any single company.")
