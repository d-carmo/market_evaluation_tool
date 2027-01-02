"""AI brief tab: the analyst's conclusion, its ideas per period and how good it has been."""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from ui.api_client import APIClient
from ui.formatting import price_text

logger = logging.getLogger(__name__)


def _pct(value: float | None, digits: int = 0) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _points(value: float) -> str:
    return f"{value * 100:+.2f}"


def _plain(text: str) -> str:
    """Show dollar signs as such; Streamlit would read a pair of them as a formula."""
    return text.replace("$", "\\$")


def _render_period(part: dict) -> None:
    index_better = part["better_odds"] == "index"
    cols = st.columns(4)
    cols[0].metric("Better odds", "S&P 500 fund" if index_better else "The ideas below")
    cols[1].metric("Fund gains: AI estimate", f"{part['chance_index_up']}%")
    cols[1].caption(f"Past 5 years: {_pct(part['index_gained'])}")
    cols[2].metric("Top 20 beat the fund", _pct(part["picks_beat"]),
                   help="Share of periods in the past five years, after trading costs. The ideas come from this list.")
    cols[3].metric("Proven?", "✅ Yes" if part["picks_proven"] else "No",
                   help="Whether the top 20 reliably beat the fund in testing. The AI's own choice among them is not "
                        "covered by that test; see its record at the bottom.")
    st.markdown(_plain(part["summary"]))
    for idea in part["ideas"]:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f"**{_plain(idea['name'])}** ({idea['ticker']})")
            right.markdown(f"**{idea['chance_beat_index']}%** to beat the fund")
            left.markdown(f"{_plain(idea['why'])}\n\n**Risk:** {_plain(idea['risk'])}\n\n"
                          f"**Would change this view:** {_plain(idea['would_change'])}")
            facts = [f"Price {price_text(idea['price'])}" if idea["price"] else None,
                     f"Rank {idea['rank']}" if idea["rank"] else None,
                     f"Normal swing ±{_pct(idea['typical_move'], 1)}" if idea["typical_move"] else None]
            right.caption(_plain("  \n".join(f for f in facts if f)))
    st.caption("Chances are the AI's estimates, not test results. 50% is a coin flip against the fund.")


def _render_record(live: list[dict], practice: dict | None) -> None:
    st.subheader("How good is the analyst?")
    if live:
        st.markdown("**Live ideas so far**")
        st.dataframe(pd.DataFrame([{
            "Period": f"{r['days']} days", "Briefs": r["briefs"], "Ideas": r["n"],
            "Average result": f"{_points(r['average'])}%", "S&P 500 fund": f"{_points(r['index_average'])}%",
            "AI said: beats the fund": _pct(r["said"]), "Did beat it": _pct(r["happened"]),
        } for r in live]), use_container_width=True, hide_index=True)
    else:
        st.caption("No live results yet. Ideas are scored once their period has passed.")

    if not practice:
        st.caption("Not tested on the past yet. Run `python ai_replay.py` in the project folder.")
        return
    st.markdown(f"**Tested on the past:** {practice['windows']} windows, {practice['first']} to {practice['last']}")
    st.dataframe(pd.DataFrame([{
        "Period": f"{s['days']} days",
        "AI choices beat the fund": _pct(s["beat"]), "Top 20 beat the fund": _pct(s["ranking_beat"]),
        "AI average": f"{_points(s['average'])}%", "Top 20 average": f"{_points(s['ranking_average'])}%",
        "S&P 500 fund": f"{_points(s['index_average'])}%",
        "Lead over the fund (likely range)":
            f"{_points(s['lead'])} ({_points(s['lead_low'])} to {_points(s['lead_high'])})",
        "AI said per stock": _pct(s["said"]), "Happened": _pct(s["happened"]),
        "Proven": "✅ Yes" if s["proven"] else "No",
    } for s in practice["scores"]]), use_container_width=True, hide_index=True)
    st.caption("At the end of each window the AI saw only what was known then, chose 5 of the top 20, and was compared "
               "with what happened next, after trading costs. Names and dates were hidden so it could not simply "
               "remember. News was left out for the same reason, so only live results show whether news helps. "
               "**Proven** means the whole likely range is above zero.")
    for s in practice["scores"]:
        if s["over_ranking_low"] > 0:
            st.markdown(f"✅ **Proven:** over {s['days']} days its choices beat simply buying the whole top 20.")
    if not any(s["over_ranking_low"] > 0 for s in practice["scores"]):
        st.info("**Its choices were not reliably better than simply buying the whole top 20.** Use the brief to "
                "understand the picks and their risks, not as a better stock picker.")
    if practice["lessons"]:
        with st.expander(f"What it learned from those windows ({len(practice['lessons'])} lessons)"):
            for item in practice["lessons"]:
                st.markdown(f"- {_plain(item['lesson'])} *({_plain(item['support'])})*")
            effect = practice["lessons_effect"]
            if effect:
                compared = ", ".join(f"{p['days']} days {_points(p['lead_with'])} with and {_points(p['lead_without'])} "
                                     "without" for p in effect["periods"])
                st.caption(f"Do they help? Lead over the fund in the same {effect['windows']} windows: {compared}. "
                           + ("So the live brief uses them." if effect["used"] else
                              "They did not make the calls better, so the live brief does not use them."))


def render(client: APIClient) -> None:
    left, right = st.columns([4, 1])
    left.header("AI brief")
    try:
        report = client.brief()
    except Exception as exc:
        logger.error("Cannot load the AI brief: %s", exc)
        st.error("Cannot load the AI brief.")
        return
    brief = report["brief"]
    if report["enabled"] and right.button("Write a new brief", use_container_width=True, disabled=report["writing"]):
        try:
            client.refresh_brief()
            st.info("The analyst is writing. Reload the page in two or three minutes.")
        except Exception as exc:
            logger.error("Brief refresh failed: %s", exc)
            st.error("The brief could not be started.")
    elif report["writing"]:
        st.info("The analyst is writing a new brief. Reload the page in a minute or two.")
    if report["error"]:
        st.warning(f"The last brief could not be written{', so this is an older one' if brief else ''}: {report['error']}")
    if not report["enabled"]:
        st.info("The AI analyst is turned off. Set `AI_ENABLED=true` in `.env` and restart the API.")

    if brief:
        st.subheader(_plain(brief["headline"]))
        st.markdown(_plain(brief["summary"]))
        for tab, part in zip(st.tabs([f"Next {p['days']} days" for p in brief["horizons"]]), brief["horizons"]):
            with tab:
                _render_period(part)
        links, watch = st.columns(2)
        with links:
            st.subheader("What connects")
            for c in brief["connections"]:
                label = "tested" if c["strength"] == "tested" else "the AI's reading, not tested"
                st.markdown(f"**{_plain(c['finding'])}**  \n{_plain(c['evidence'])}  \n*{label}*")
        with watch:
            st.subheader("What to watch")
            for w in brief["watch"]:
                st.markdown(f"**{_plain(w['date'])}:** {_plain(w['what'])}")
            st.subheader("Crypto")
            st.markdown(_plain(brief["crypto"]))
        st.caption(f"Written {brief['generated_at'][:16].replace('T', ' ')} UTC by {brief['model']}, with prices of "
                   f"{brief['bar_at'][:10]}. Rewritten when the picks or the news change.")
    elif report["enabled"] and not report["writing"] and not report["error"]:
        st.info("No brief yet. The first one is written after the next update, or press **Write a new brief**.")
    st.divider()
    _render_record(report["live"], report["practice"])
    st.caption("For research, not financial advice.")
