"""News & events tab: what is open now, what is coming, and how each pattern has done."""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import streamlit as st

from ui.api_client import APIClient

logger = logging.getLogger(__name__)

_KINDS = {"fed": "Fed decision", "jobs": "US jobs report", "inflation": "US inflation report",
          "launch": "Crypto launch"}
_PATTERNS = {
    "company": "Company in the news, move over 3x usual",
    "company_moderate": "Company in the news, move 2x to 3x usual",
    "launch": "Coin after a crypto launch",
    "banks_after_rise": "US banks (XLF) after a rate rise",
    "rise_talk": "Nasdaq 100 (QQQ) in rate-rise talk",
}
_EXPECTED = {"company": "Keeps going", "company_moderate": "Keeps going", "launch": "Falls",
             "banks_after_rise": "Falls", "rise_talk": "Lags"}
_FEW = 20            # fewer cases than this prove little, whatever their average
# The second step recalculates this tab; without it the new headlines wait for the daily update.
_COLLECT = ("Headlines are not downloaded automatically. Run this in the project folder, then reload the page:\n\n"
            "```bash\n.venv/bin/python scripts/collect_news.py && .venv/bin/python news_signals.py\n```")
_CALLS = {"cut": "a cut", "hold": "no change", "rise": "a rise"}


def verdict(record: dict) -> str:
    """Plain reading of a pattern's five-year record."""
    if record["n"] == 0:
        return "No cases yet"
    if record["low"] is not None and record["low"] <= 0:
        return "Not reliable"
    if record["low"] is None or record["n"] < _FEW:
        return "Too few cases"
    return "Held up"


def live_record(cases: list[dict], pattern: str, days: int | None = None) -> dict:
    """Finished and waiting cases of the live log, with their average lead."""
    mine = [c for c in cases if c["pattern"] == pattern and (days is None or c["days"] == days)]
    done = [c for c in mine if c["result"] is not None]
    leads = [(c["result"] - c["usual"]) * c["direction"] for c in done]
    return {"n": len(done), "waiting": len(mine) - len(done),
            "lead": sum(leads) / len(leads) if leads else None}


def _points(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.1f} pts"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.1f}%"


def _day(text: str) -> str:
    return f"{date.fromisoformat(text[:10]):%a %d %b %Y}"


def render(client: APIClient) -> None:
    try:
        report = client.news()
    except Exception:
        logger.exception("Failed to load news signals")
        st.error("Could not load news and events. Check the API server logs.")
        return
    if not report:
        st.info("Nothing here yet. This tab fills after the next daily update, or run "
                "`python news_signals.py`.")
        return
    _freshness(report)
    records = {(r["pattern"], r["days"]): r for r in report["records"]}
    _companies(report, records)
    st.divider()
    left, right = st.columns(2)
    with left:
        _calendar(report)
    with right:
        _rates(report, records)
    st.divider()
    _launches(report, records)
    st.divider()
    _records(report)
    _live(report)


def _freshness(report: dict) -> None:
    until = report["news_until"]
    st.caption(f"Prices up to {report['bar_at']}, headlines up to {until or 'never'}. News does not change "
               "the UP/DOWN trends: in testing it did not improve them.")
    if until is None:
        st.warning("No headlines collected yet, so company signals cannot appear. " + _COLLECT)
    elif (date.fromisoformat(report["bar_at"]) - date.fromisoformat(until)).days > 0:
        st.warning(f"Headlines stop at {until}, so newer company signals are missing. " + _COLLECT)


def _companies(report: dict, records: dict) -> None:
    st.subheader("Companies in the news")
    tested = records.get(("company", 7))
    if tested and tested["n"]:
        st.markdown(
            f"When an S&P 500 stock moved over **3 times its usual day** with **3 or more headlines**, it "
            f"tended to keep going the same way. Over the last {report['years']} years ({tested['n']} cases) it "
            f"did {_points(tested['lead'])} better in that direction than the average stock in the next 7 days, "
            f"and moved that way {tested['right'] * 100:.0f}% of the time.")
    if not report["companies"]:
        st.info("No company qualifies right now. Expect about two a month.")
        return
    st.dataframe(pd.DataFrame([{
        "Ticker": c["ticker"], "Company": c["name"], "Day": c["event_on"],
        "Move that day": _percent(c["move"]), "Times its usual": f"{c['size']:.1f}x",
        "Headlines": c["headlines"],
        "Tends to": "Keep rising" if c["direction"] > 0 else "Keep falling",
        "Since next open": _percent(c["since_open"]), "Watch until": c["watch_until"],
        "On your list": "Yes" if c["in_watchlist"] else "",
    } for c in report["companies"]]), use_container_width=True, hide_index=True)
    st.caption("A tendency, not a promise: single stocks often go the other way. For a falling stock the "
               "useful part is not to buy the dip too early.")
    with st.expander("Headlines"):
        st.dataframe(pd.DataFrame([{"Ticker": c["ticker"], "Headline": h["headline"], "Link": h["url"]}
                                   for c in report["companies"] for h in c["links"]]),
                     use_container_width=True, hide_index=True,
                     column_config={"Link": st.column_config.LinkColumn(display_text="Open")})


def _calendar(report: dict) -> None:
    st.subheader("Coming up")

    def bigger(kind: str, market: str) -> str:
        size = report["day_sizes"].get(kind, {}).get(market)
        return "—" if size is None else f"{(size['ratio'] - 1) * 100:+.0f}%"

    rows = [{"Date": _day(e["date"]), "Event": e["name"] or _KINDS.get(e["kind"], e["kind"]),
             "S&P 500 moves": bigger(e["kind"], "stocks"), "Bitcoin moves": bigger(e["kind"], "bitcoin")}
            for e in report["calendar"]]
    if not rows:
        st.caption("No dates in the next weeks. Add them to `market_events.csv`.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"How much bigger moves were than on other days over the last {report['years']} years, up or "
               "down. It says nothing about direction.")


def _rates(report: dict, records: dict) -> None:
    st.subheader("Next Fed decision")
    outlook = report["outlook"]
    if outlook is None:
        st.caption("No outlook: the next meeting or the bill rate is missing.")
        return
    a, b = st.columns(2)
    a.metric("Meeting", f"{date.fromisoformat(outlook['meeting']):%d %b %Y}",
             delta=f"in {outlook['days_left']} days", delta_color="off")
    b.metric("Treasury bills point to", _CALLS[outlook["call"]])
    better = outlook["right"] - outlook["hold_share"]
    st.markdown(
        f"3-month bills pay {outlook['bills']:.2f}% against the Fed's {outlook['rate']:g}%. This many days "
        f"before a meeting, bills called {outlook['right'] * 100:.0f}% of the last {outlook['n']} decisions "
        f"right; always saying \"no change\" got {outlook['hold_share'] * 100:.0f}%."
        + (" **So this early it is no better than a guess.**" if better < 0.05 else ""))
    talk = report["talk"]
    if talk is not None:
        lean = "leaning to a cut" if talk > 0.4 else "leaning to a rise" if talk < -0.4 else "not leaning clearly"
        st.caption(f"Fed headlines of the last 7 days: {lean}.")
    if outlook["call"] == "rise" and (banks := records.get(("banks_after_rise", 1))) and banks["n"]:
        st.caption(f"If it is a rise: US banks fell the day after {banks['right'] * 100:.0f}% of the last "
                   f"{banks['n']} rises, {_percent(banks['result'])} on average. {verdict(banks)}.")
    if (talk_on := report["rise_talk_open"]) and (tested := records.get(("rise_talk", 0))) and tested["n"]:
        st.caption(f"Rate-rise talk since {talk_on['since']}: the Nasdaq 100 lagged by "
                   f"{abs(tested['lead']) * 100:.1f} points until the meeting in {tested['n']} earlier cases. "
                   f"{verdict(tested)}." if tested["lead"] > 0 else
                   f"Rate-rise talk since {talk_on['since']}. {verdict(tested)}.")


def _launches(report: dict, records: dict) -> None:
    st.subheader("Crypto launches")
    tested = records.get(("launch", 7))
    if tested and tested["n"]:
        st.markdown(f"When a new fund, futures contract or listing started trading, the coin was lower a week "
                    f"later in **{round(tested['right'] * tested['n'])} of {tested['n']}** cases since 2017, "
                    f"{_percent(tested['result'])} on average. Few cases, so treat it as a warning not to rush "
                    "in on launch day.")
    if report["launches"]:
        st.dataframe(pd.DataFrame([{"Date": _day(e["date"]), "Launch": e["name"],
                                    "Coin": e["ticker"].removesuffix("-USD")} for e in report["launches"]]),
                     use_container_width=True, hide_index=True)
    else:
        st.caption("None recent or planned. When you hear of one, add a line to `market_events.csv`, for "
                   "example `2027-02-01,launch,US spot Cardano ETF,ADA-USD,`.")


def _records(report: dict) -> None:
    st.subheader("How the patterns have done")
    rows = []
    for r in report["records"]:
        live = live_record(report["live"], r["pattern"], r["days"] or None)
        rows.append({
            "Pattern": _PATTERNS.get(r["pattern"], r["pattern"]), "Expected": _EXPECTED.get(r["pattern"], ""),
            "Period": "to the meeting" if r["days"] == 0 else f"{r['days']} day{'s' * (r['days'] > 1)}",
            "Cases": r["n"], "Lead over usual": _points(r["lead"]),
            "95% range": "—" if r["low"] is None else f"{r['low'] * 100:+.1f} to {r['high'] * 100:+.1f}",
            "Went that way": "—" if r["right"] is None else f"{r['right'] * 100:.0f}%",
            "Verdict": verdict(r),
            "New cases": live["n"],
            "New lead": _points(live["lead"]),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(f"Last {report['years']} years, launches since 2017. **Lead over usual** is counted in the "
               "expected direction, before trading costs of about 0.1 points for stocks and 0.2 for coins. These patterns were picked "
               f"after looking at the past, which flatters them. **New cases**, from {report['live_from']} on, "
               "are the fair test; only finished ones are counted.")


def _live(report: dict) -> None:
    with st.expander(f"Log of new cases ({len(report['live'])})"):
        if not report["live"]:
            st.caption("None yet. Every new case is recorded here on its own and completed when its period ends.")
            return
        st.dataframe(pd.DataFrame([{
            "Day": c["event_on"][:10], "Pattern": _PATTERNS.get(c["pattern"], c["pattern"]),
            "Ticker": c["ticker"], "What happened": c["detail"],
            "Expected": "Rise" if c["direction"] > 0 else "Fall", "Days": c["days"],
            "Result": "waiting" if c["result"] is None else _percent(c["result"]),
            "Usual": _percent(c["usual"]), "Recorded": c["seen_at"][:10],
        } for c in report["live"]]), use_container_width=True, hide_index=True)
