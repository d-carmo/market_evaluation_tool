"""Strategies tab: a guide to what works, what to hold, and how it is going."""
from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import strategy_guide as guide
from ui.api_client import APIClient
from ui.formatting import price_text

logger = logging.getLogger(__name__)

_GUIDE = {
    "index": ("Index fund", "Own the whole S&P 500 through one low-cost fund",
              "Years", "Almost none", "The core of most portfolios"),
    "momentum": ("Momentum", "The 30 index members that rose most over the past year, "
                 "ignoring the last month", "Renew monthly", "Monthly trades",
                 "Accepting sharp reversals for a possible extra gain"),
    "quality_value": ("Quality and value", "The 30 members that best combine sound finances with a "
                      "low price, compared with their sector", "Renew monthly", "Monthly trades",
                      "Patient investors; it can lag for years"),
    "trend": ("Trend following", "The index while it is above its 200-day average, otherwise "
              "cash earning interest", "Check monthly", "A few trades a year",
              "Limiting large losses, at the cost of some growth"),
    "rebound": ("Short-term rebounds", "The 7-day trade block from Top picks, renewed every week",
                "7 days", "Weekly trades", "A small, active part of your money"),
}
_CRYPTO = {"bitcoin": "Bitcoin", "bitcoin_trend": "Bitcoin, trend following",
           "ethereum": "Ethereum", "ethereum_trend": "Ethereum, trend following"}
_OPTIONS = {"picks": "Top 20 picks", "focused": "Focused block (10 stocks)", "spread": "Spread block (15 stocks)"}
_LIGHTS = {"green": ("🟢 Green", "The market is rising and calm."),
           "amber": ("🟠 Amber", "The market is rising but nervous. Expect larger swings."),
           "red": ("🔴 Red", "The S&P 500 is below its 200-day average. Large losses were about "
                             "twice as big in such periods.")}
# Fixed colour per strategy, (light, dark) theme
_COLOURS = {"index": ("#257de0", "#338ced"), "momentum": ("#f47230", "#e76624"),
            "quality_value": ("#00b894", "#00a888"), "trend": ("#f2a600", "#d28e05"),
            "rebound": ("#ee7fac", "#e24d8b"),
            "bitcoin": ("#008a17", "#0aac23"), "bitcoin_trend": ("#008a17", "#0aac23"),
            "ethereum": ("#6a4ce2", "#9887ef"), "ethereum_trend": ("#6a4ce2", "#9887ef")}


def _name(key: str) -> str:
    return "Savings" if key == "cash" else _CRYPTO.get(key) or _OPTIONS.get(key) or _GUIDE[key][0]


def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:+.{digits}f}%"


def _verdict(key: str, result: dict, index: dict) -> str:
    return "The yardstick" if key == "index" else guide.verdict(result, index)


def _table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _lines(dates: list[str], series: dict[str, list], label: str, key: str) -> None:
    """One line per strategy, showing what an amount grew to."""
    dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"
    fig = go.Figure()
    for name, values in series.items():
        colour = _COLOURS[name][dark] if name in _COLOURS else ("#efefef" if dark else "#333333")
        fig.add_trace(go.Scatter(
            x=dates, y=values, mode="lines", name=_name(name) if name in _COLOURS else name,
            line=dict(color=colour, width=2, dash="dash" if name in _CRYPTO and "trend" in name else None), hovertemplate="$%{y:,.0f}"))
    fig.update_layout(hovermode="x unified", height=420, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis=dict(title=label, tickprefix="$", tickformat=",.0f"), showlegend=True,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True, key=key)


# ── Views ─────────────────────────────────────────────────────────────────────

def _use_mix(mix: dict[str, int], amount: int) -> None:
    """Fill in Build a mix with a suggested one."""
    st.session_state["mix_amount"] = amount
    for name in (*_GUIDE, "cash", *_CRYPTO):
        st.session_state[f"mix_{name}"] = mix.get(name, 0)


def _span(years: int) -> str:
    return "12 months" if years == 1 else f"{years} years"


def _odds(report: dict) -> None:
    def name(key: str) -> str:
        return "S&P 500 fund" if key == "index" else _name(key)

    periods = sorted({o["days"] for o in report.get("odds", [])})
    if not periods:
        st.info("The odds appear after the next update.")
        return
    st.subheader("Best odds for the next days")
    proven = sorted({_name(o["name"]) for o in report["odds"] if o["proven"]})
    if proven:
        st.success(f"✅ **Proven to beat the S&P 500:** {', '.join(proven)}.")
    for column, days in zip(st.columns(len(periods)), periods):
        best = guide.best_odds(report, days)
        if best is None:
            continue
        gain, beat = best
        with column.container(border=True):
            st.markdown(f"**{days} days**")
            for label, key, best in (("Likeliest to gain", "gain", gain),
                                     ("Likeliest to beat the S&P 500", "beat", beat)):
                st.caption(label)
                record = best["recent"]
                st.markdown(f"#### {name(best['name'])}: {record[key] * 100:.0f}%")
                st.caption(f"Why: {'gained' if key == 'gain' else 'beat the fund'} that often over the last "
                           f"{_span(best['years'])}. Average {_pct(record['average'])}, bad case {_pct(record['bad'])}.")
    days = st.radio("Period", periods, index=len(periods) - 1, format_func=lambda d: f"{d} days",
                    horizontal=True, key="odds_period")
    _table([{
        "Option": name(o["name"]),
        "Proven": "✅ Yes" if o["proven"] else "Yardstick" if o["name"] == "index" else "No",
        "Chance of a gain": f"{r['gain'] * 100:.0f}%",
        "Chance to beat S&P 500": "—" if o["name"] == "index" else f"{r['beat'] * 100:.0f}%" + (
            f" (same {r['same'] * 100:.0f}%)" if r["same"] else ""),
        "Likely true chance": "—" if o["name"] == "index" else
        f"{r['beat_low'] * 100:.0f} to {r['beat_high'] * 100:.0f}%",
        "Average result": _pct(r["average"]), "Bad case (1 in 20)": _pct(r["bad"]),
        "Based on": f"Last {_span(o['years'])}",
        "Longer record: gain / beat": f"{o['longest']['gain'] * 100:.0f}%" + (
            "" if o["name"] == "index" else f" / {o['longest']['beat'] * 100:.0f}%"),
        "Today": "Its rule says stay in cash" if o["in_cash"] else "",
    } for o in guide.ranked_odds(report, days) for r in [o["recent"]]])
    st.caption("Share of past periods, after trading costs, compared with an S&P 500 fund over the same days. Crypto counts "
               "the last 12 months, because it changes faster; its longer record is five years. For the rest "
               "that is five years, and since 2017. 50% is a coin toss. Trend following earns interest while in cash, which counts as a gain. **Same** counts periods in which the option held the fund itself. **Proven** means the average lead over the "
               "fund is too large to be luck, over both the recent and the longer record. A high chance of a gain mostly reflects a rising market, so compare it with the "
               "fund's. A frequent small gain can still come with a rare large loss: see the bad case.")


def _guide(report: dict) -> None:
    suggestions = guide.suggest(report)
    st.markdown("A suggestion for each strategy today. These are **best guesses** based on the tests, "
                "the market light and common rules of thumb. They do not know your situation.")
    _odds(report)
    st.subheader("When do you need the money?")
    st.table(pd.DataFrame(guide.by_time(report), columns=["Needed in", "Best guess"]).set_index("Needed in"))

    st.subheader("A starting mix")
    c1, c2 = st.columns([2, 1])
    comfort = c1.radio("How much risk suits you?", list(guide.MIXES), index=1, horizontal=True,
                       key="guide_comfort")
    amount = int(c2.number_input("Amount ($)", min_value=100, value=10000, step=500, key="guide_amount"))
    mix = guide.mix_for(comfort, suggestions)
    monthly = report["monthly"]
    if all(n in monthly for n in mix):
        returns = pd.DataFrame({n: monthly[n] for n in mix}, dtype=float).dropna()
        value = (1 + sum(returns[n] * p / 100 for n, p in mix.items())).cumprod()
        drop = (value / value.cummax().clip(lower=1) - 1).min()
        crash = next(s for s in report["strategies"] if s["name"] == "index")["longest"]["worst_drop"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Growth per year in testing", _pct(value.iloc[-1] ** (12 / len(value)) - 1))
        c2.metric("Worst drop in testing", _pct(drop, 0))
        c3.metric("That drop on your amount", f"-${-drop * amount:,.0f}")
        st.caption(f"Tested over the last {len(value) / 12:.0f} years, after trading costs and before tax. "
                   f"Those years had no crash like 2008, when the index fund alone lost {-crash * 100:.0f}%. "
                   "Results with momentum or Bitcoin look better than they should, because today's list "
                   "holds the stocks and coins that did well.")
        st.button("Copy this mix to Build a mix", on_click=_use_mix, args=(mix, amount), key="guide_use",
                  help="Fills in the Build a mix view, where you can change the parts.")
    else:
        st.info("The test of this mix appears after the next update.")

    st.subheader("Each strategy today")
    rows = [{"Strategy": _name(s.strategy), "Suggestion": s.stance,
             "Part": f"{mix[s.strategy]}%" if s.strategy in mix else "—",
             "Amount": f"${amount * mix[s.strategy] / 100:,.0f}" if s.strategy in mix else "—",
             "What to do now": s.now} for s in suggestions]
    if mix.get("cash"):
        rows.append({"Strategy": _name("cash"), "Suggestion": guide.CORE, "Part": f"{mix['cash']}%",
                     "Amount": f"${amount * mix['cash'] / 100:,.0f}",
                     "What to do now": "Keep it in a savings account or money market fund."})
    st.table(pd.DataFrame(rows).set_index("Strategy"))
    for s in suggestions:
        with st.expander(f"{_name(s.strategy)}: {s.stance}"):
            st.markdown("\n".join(f"- **{label}:** {text}".replace("$", "\\$") for label, text in (
                ("Now", s.now), ("How", s.how), ("When to sell or review", s.leave),
                ("What would change this", s.rethink), ("How sure", s.confidence))))
            if s.strategy in report.get("shortlists", {}):
                _shortlist(report, s.strategy, amount * mix.get(s.strategy, 0) / 100)


def _shortlist(report: dict, name: str, amount: float) -> None:
    companies = {c["ticker"]: c for c in report["companies"]}
    short = report["shortlists"][name]
    if not short["tickers"]:
        return
    each = amount / len(short["tickers"])
    _table([{"Ticker": t, "Company": companies[t]["name"], "Sector": companies[t]["sector"],
             "Price": price_text(companies[t]["price"]), "Valuation": companies[t]["valuation"],
             **({"Buy for": f"${each:,.0f}"} if amount else {})} for t in short["tickers"]])
    full = next(s["longest"] for s in report["strategies"] if s["name"] == name)
    ten = short["tested"]
    st.caption(f"The ten best-ranked stocks, at most three per sector. In testing, ten grew "
               f"{_pct(ten['growth'])} a year with a worst drop of {_pct(ten['worst_drop'], 0)}; all 30 grew "
               f"{_pct(full['growth'])} with {_pct(full['worst_drop'], 0)}. Valuation is for information: "
               "leaving out overvalued stocks did not help.")


def _summary(report: dict) -> None:
    light = report["light"]
    title, meaning = _LIGHTS[light["now"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Market light", title, help="Green: S&P 500 above its 200-day average. Amber: above, "
                                          "but the VIX fear index is over 25. Red: below.")
    c2.metric("S&P 500 vs its 200-day average", _pct(light["index_vs_average"]))
    c3.metric("VIX fear index", f"{light['vix']:.0f}", help="Below 20 is calm, above 25 is nervous.")
    st.caption(f"{meaning} Changed colour after {light['since']}.")

    tested = {s["name"]: s for s in report["strategies"]}
    winners = [_name(n) for n, s in tested.items()
               if n != "index" and s["longest"]["lead_index"][1] > 0]
    if winners:
        st.success(f"✅ **Proven to beat the index fund in testing:** {', '.join(winners)}.")
    else:
        st.info("**None is proven to beat the index fund yet.** Some were ahead: the Guide ranks them by "
                "their odds. The index fund is the sensible core and the others smaller additions.")
    _table([{
        "Strategy": _name(n), "Test result": _verdict(n, s["longest"], tested["index"]["longest"]),
        "Growth per year": _pct(s["recent"]["growth"]), "Worst drop": _pct(s["recent"]["worst_drop"], 0),
        "Hold": _GUIDE[n][2], "Effort": _GUIDE[n][3],
    } for n, s in tested.items()])
    st.caption(f"Growth and drop are measured over the same months, {tested['index']['recent']['since'][:4]}"
               f" to {report['bar_at'][:4]}, after trading costs and before tax. Past results do not "
               "guarantee future ones.")

    st.subheader("How each strategy works")
    for n in tested:
        st.markdown(f"- **{_name(n)}:** {_GUIDE[n][1]}. *Suits: {_GUIDE[n][4][0].lower()}{_GUIDE[n][4][1:]}.*")

    st.subheader("What the light has meant")
    _table([{
        "Light": _LIGHTS[s["light"]][0], "Share of days": f"{s['share'] * 100:.0f}%",
        "S&P 500 over the next month": _pct(s["next_month"]),
        "Chance it rose": f"{s['chance_up'] * 100:.0f}%", "Bad month (1 in 20)": _pct(s["bad_month"]),
        "7-day block vs S&P 500": "—" if s["block_lead"] is None else
        f"{s['block_lead'] * 100:+.2f} pts ({s['block_range'][0] * 100:+.2f} to "
        f"{s['block_range'][1] * 100:+.2f}, {s['block_weeks']} weeks)",
    } for s in light["states"]])
    st.caption(f"S&P 500 since {light['tested_from'][:4]}, blocks since 2017. Red is a warning about "
               "the size of losses, not a sell signal: the market still rose more often than it fell.")


def _compare(report: dict) -> None:
    months = report["monthly"]
    names = [s["name"] for s in report["strategies"]]
    returns = pd.DataFrame({n: months[n] for n in names}, dtype=float)
    growth = 1000 * (1 + returns).cumprod()
    st.subheader("What $1,000 would have become")
    _lines(months["month"], {n: growth[n].tolist() for n in names}, "Value", "compare_chart")
    window = st.radio("Period", ["Same months for all", "Longest available"], horizontal=True,
                      key="strategy_window")
    which = "recent" if window.startswith("Same") else "longest"
    _table([{
        "Strategy": _name(s["name"]), "Since": r["since"][:7], "Growth per year": _pct(r["growth"]),
        "Lead over index per year (95% range)": "—" if s["name"] == "index" else
        f"{r['lead_index'][0] * 100:+.1f} pts ({r['lead_index'][1] * 100:+.1f} to {r['lead_index'][2] * 100:+.1f})",
        "Years ahead of index": "—" if s["name"] == "index" else f"{r['years_ahead']} of {r['years']}",
        "Worst drop": _pct(r["worst_drop"], 0), "Worst year": _pct(r["worst_year"], 0),
        "Months that gained": f"{r['months_up'] * 100:.0f}%",
    } for s in report["strategies"] for r in [s[which]]])
    st.caption("A range that includes zero means the lead could be luck. Stock-picking results are "
               "flattered, because companies that have left the index are missing. Drops are measured "
               "at month ends, so the worst moments were deeper.")

    st.subheader("Reality check: funds you can actually buy")
    _table([{
        "Fund": f["ticker"], "Closest strategy": _name(f["strategy"]), "Since": f["since"][:7],
        "Growth per year": _pct(f["growth"]),
        "Lead over index per year (95% range)": f"{f['lead_index'][0] * 100:+.1f} pts "
        f"({f['lead_index'][1] * 100:+.1f} to {f['lead_index'][2] * 100:+.1f})",
        "Worst drop": _pct(f["worst_drop"], 0)} for f in report["funds"]])
    st.caption("Real results of a momentum (MTUM), a quality (QUAL) and a value (VLUE) fund, with no "
               "hindsight in them.")


def _holdings(report: dict) -> None:
    companies = {c["ticker"]: c for c in report["companies"]}
    choice = st.selectbox("Strategy", list(report["holdings"]), format_func=_name, index=1,
                          key="strategy_holdings")
    st.markdown(f"**{_GUIDE[choice][1]}.** {_GUIDE[choice][2]}.")
    held = report["holdings"][choice]
    if choice in ("index", "trend"):
        st.metric("Hold now", "Cash earning interest" if held == ["CASH"] else "S&P 500 fund (e.g. SPY)")
        if choice == "trend":
            st.caption("The rule is checked at the end of each month.")
        return
    if not held:
        st.info("No holdings yet. They appear after the next update.")
        return
    _table([{
        "Ticker": t, "Company": c.get("name", t), "Sector": c.get("sector", "—"),
        "Price": price_text(c["price"]) if c else "—", "Valuation": c.get("valuation", "—"),
        "Past year (excl. last month)": _pct(c.get("momentum"), 0),
        "Above 200-day average": {True: "Yes", False: "No"}.get(c.get("above_trend"), "—"),
        "On your list": "Yes" if c.get("in_watchlist") else "",
    } for t in held for c in [companies.get(t, {})]])
    sectors = pd.Series([companies[t]["sector"] for t in held if t in companies]).value_counts()
    if len(sectors):
        parts = "sized by risk (amounts on the Top picks tab)" if choice == "rebound" else "in equal parts"
        st.caption(f"{len(held)} companies {parts}, using prices of {report['bar_at']}. Largest "
                   f"sector: {sectors.index[0]} ({sectors.iloc[0]}). Results are for the whole list, "
                   "not any single company.")
    if choice != "rebound":
        funds = [f["ticker"] for f in report["funds"] if f["strategy"] == choice]
        st.caption(f"A fund of this type (for example {' or '.join(funds)}) is far less work than "
                   "30 separate stocks.")


def _range(value: float | None) -> str:
    return "—" if value is None else f"{abs(value) * 100:.0f}% {'cheaper' if value < 0 else 'dearer'}"


def _valuation(report: dict) -> None:
    st.markdown("Each company's price is compared with **its sector today** and with **its own past "
                "five years**, using earnings, cash flow and book value. It is called undervalued or "
                "overvalued only when both differ from usual by enough and agree.")
    c1, c2, c3 = st.columns([1, 2, 2])
    mine = c1.toggle("Only my tickers", value=True, key="valuation_mine")
    labels = c2.multiselect("Valuation", ["Undervalued", "Fair", "Mixed", "Overvalued", "Unknown"],
                            key="valuation_labels", placeholder="All")
    search = c3.text_input("Find a company", key="valuation_search").strip().lower()
    rows = [c for c in report["companies"]
            if (not mine or c["in_watchlist"] or search) and (not labels or c["valuation"] in labels)
            and (not search or search in c["ticker"].lower() or search in c["name"].lower())]
    order = {"Undervalued": 0, "Fair": 1, "Mixed": 2, "Overvalued": 3, "Unknown": 4}
    rows.sort(key=lambda c: (order[c["valuation"]], c["ticker"]))
    if rows:
        _table([{
            "Ticker": c["ticker"], "Company": c["name"], "Valuation": c["valuation"],
            "Compared with sector": _range(c["price_vs_peers"]),
            "Compared with own past": _range(c["price_vs_history"]),
            "P/E": "—" if c["pe"] is None else f"{c['pe']:.1f}",
            "Sector P/E": "—" if c["pe_sector"] is None else f"{c['pe_sector']:.1f}",
            "Finances": "—" if c["quality_rank"] is None else f"better than {c['quality_rank'] * 100:.0f}%",
            "Price": price_text(c["price"]),
        } for c in rows])
    else:
        st.info("No company matches.")
    st.caption("Mixed: only one of the two comparisons is far from usual, or they disagree. Unknown: the company makes a loss, is too new, or "
               "does not file quarterly accounts with the US regulator. Fast growers often look "
               "overvalued, and companies in trouble often look undervalued.")
    st.subheader("Has it paid to follow this?")
    _table([{
        "Label": v["valuation"], "Growth per year afterwards": _pct(v["growth"]),
        "Lead over average stock (95% range)": f"{v['lead_average'][0] * 100:+.1f} pts "
        f"({v['lead_average'][1] * 100:+.1f} to {v['lead_average'][2] * 100:+.1f})",
        "Worst drop": _pct(v["worst_drop"], 0)} for v in report["valuation_test"]])
    under = next(v for v in report["valuation_test"] if v["valuation"] == "Undervalued")
    st.caption("Undervalued companies reliably did better than the average stock."
               if under["lead_average"][1] > 0 else
               "Undervalued companies did not reliably do better, so use the label to understand a "
               "price, not as a reason to buy or sell.")


def _crypto(report: dict) -> None:
    data = report.get("crypto")
    if not data:
        st.info("No Bitcoin or Ethereum prices in the last update.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Bitcoin trend", "🟢 Up" if data["above_average"] else "🔴 Down",
              help="Up: Bitcoin is above its 200-day average.")
    c2.metric("Bitcoin vs its 200-day average", _pct(data["bitcoin_vs_average"], 0))
    c3.metric("Bitcoin below its peak", _pct(data["bitcoin_from_peak"], 0))
    if data["shock_on"]:
        st.warning(f"Bitcoin fell 8% or more on {data['shock_on']}. After such days other coins "
                   "typically kept falling for about a week.")

    tested = {s["name"]: s["recent"] for s in data["strategies"]}
    st.subheader("Hold or follow the trend?")
    _table([{
        "Strategy": _name(n), "Growth per year": _pct(r["growth"]), "Worst drop": _pct(r["worst_drop"], 0),
        "Worst year": _pct(r["worst_year"], 0),
        "Years ahead of index": "—" if n == "index" else f"{r['years_ahead']} of {r['years']}",
        "Test result": _verdict(n, r, tested["index"]),
        "Hold now": "S&P 500 fund" if n == "index" else
        "Cash earning interest" if data["holdings"][n] == ["CASH"] else _name(n).split(",")[0],
    } for n, r in tested.items()])
    st.caption(f"Since {tested['index']['since'][:7]}, after costs of 0.2% per trade and before tax. Trend "
               "following holds the coin while it is above its 200-day average, checked monthly, and cash "
               "otherwise. Even these results contain hindsight: Bitcoin and Ethereum are the coins that "
               "succeeded.")

    st.subheader("What a small Bitcoin part did to an index fund")
    shares = {(s["strategy"], s["share"]): s for s in data["shares"]}
    _table([{
        "In Bitcoin": f"{share * 100:.0f}%",
        "Growth per year": _pct(shares["bitcoin", share]["growth"]),
        "Worst drop": _pct(shares["bitcoin", share]["worst_drop"], 0),
        "Growth per year, trend following": _pct(shares["bitcoin_trend", share]["growth"]),
        "Worst drop, trend following": _pct(shares["bitcoin_trend", share]["worst_drop"], 0),
    } for share in sorted({s["share"] for s in data["shares"]})])
    st.caption("The rest is in the index fund, reset every month. Try other parts under Build a mix.")

    st.subheader("What the Bitcoin trend has meant")
    _table([{
        "Bitcoin": "Above its 200-day average" if s["above"] else "Below its 200-day average",
        "Share of days": f"{s['share'] * 100:.0f}%", "Typical next 30 days": _pct(s["typical_month"]),
        "Chance it rose": f"{s['chance_up'] * 100:.0f}%", "Bad month (1 in 20)": _pct(s["bad_month"], 0),
    } for s in data["states"]])
    stages = "; ".join(f"{s['halving']} cycle {_pct(s['next_180_days'], 0)}" for s in data["same_stage"])
    st.caption(f"Halving cycle: day {data['days_since_halving']}. Bitcoin over the 180 days from the same "
               f"stage of earlier cycles: {stages or 'no data'}. That is far too few cases to rely on.")

    st.subheader("Your coins")
    _table([{
        "Coin": c["ticker"].removesuffix("-USD"), "Price": price_text(c["price"]),
        "Past 30 days": _pct(c["month"], 0), "Past year": _pct(c["year"], 0),
        "vs 200-day average": _pct(c["vs_average"], 0), "Below its peak": _pct(c["from_peak"], 0),
        "Worst fall ever": _pct(c["worst_drop"], 0),
        "When Bitcoin moves 1%": "—" if c["moves_with_bitcoin"] is None else f"{c['moves_with_bitcoin']:.1f}%",
    } for c in data["coins"]])
    st.caption("Coins have no earnings, so they cannot be called under- or overvalued the way companies "
               "can. A coin far below its peak is not necessarily cheap; many never recover. Peaks and falls "
               "cover the price history available here. The usual range per coin is under Top picks.")


def _mix(report: dict) -> None:
    st.markdown("Split an amount over the strategies and see how that mix would have done. The starting "
                "values are the Balanced mix from the Guide.")
    names = [*_GUIDE, *(["cash"] if "cash" in report["monthly"] else [])]
    coins = [n for n in _CRYPTO if n in report["monthly"]]
    example = guide.mix_for("Balanced", guide.suggest(report))
    if "cash" not in names:
        example["index"] += example.pop("cash", 0)
    st.session_state.setdefault("mix_amount", 10000)
    for n in (*names, *coins):
        st.session_state.setdefault(f"mix_{n}", example.get(n, 0))
    cols = st.columns(len(names) + 1)
    amount = cols[0].number_input("Amount ($)", min_value=100, step=500, key="mix_amount")
    parts = {n: c.number_input(f"{_name(n)} (%)", 0, 100, step=5, key=f"mix_{n}")
             for n, c in zip(names, cols[1:])}
    if coins:
        parts.update({n: c.number_input(f"{_name(n)} (%)", 0, 100, step=5, key=f"mix_{n}")
                      for n, c in zip(coins, st.columns(len(coins)))})
    total = sum(parts.values())
    if total != 100:
        st.warning(f"The parts add up to {total}%. Make them 100%.")
        return
    returns = pd.DataFrame({n: report["monthly"][n] for n in (*names, *coins)}, dtype=float,
                           index=report["monthly"]["month"])
    # Ethereum has a shorter history; only months in which every chosen part existed count
    returns = returns.dropna(subset=[n for n, p in parts.items() if p]).dropna(axis=1)
    mixed = sum(returns[n] * p / 100 for n, p in parts.items() if p)
    lines = {"Your mix": mixed, "index": returns["index"]}
    cols = st.columns(3)
    for col, (label, r) in zip(cols, (("Your mix", mixed), ("Index fund only", returns["index"]))):
        value = (1 + r).cumprod()
        col.metric(f"{label}: growth per year", _pct(value.iloc[-1] ** (12 / len(r)) - 1))
        col.caption(f"Worst drop {_pct((value / value.cummax().clip(lower=1) - 1).min(), 0)}")
    cols[2].metric("Your mix would now be", f"${amount * (1 + mixed).prod():,.0f}")
    cols[2].caption(f"Index fund only: ${amount * (1 + returns['index']).prod():,.0f}")
    _lines(returns.index.tolist(), {n: (amount * (1 + r).cumprod()).tolist() for n, r in lines.items()},
           "Value", "mix_chart")
    st.caption(f"Tested since {returns.index[0][:7]}, reset to these parts every month, "
               "before tax. Do not tune the parts to the best past result; it will not repeat.")


def _paper(report: dict) -> None:
    paper = report["paper"]
    st.markdown("Every strategy is followed with pretend money from the day it was switched on. This is "
                "the honest test, because nothing about it can be known in advance.")
    names = [n for n in (*_GUIDE, *_CRYPTO) if paper.get(n)]
    if not names:
        st.info(f"Started {paper.get('started') or 'with the next update'}. The first values appear once "
                "the next trading day is recorded.")
        return
    values = pd.DataFrame({n: paper[n] for n in names}, dtype=float)
    if len(values) > 1:
        for key, group in (("stocks", list(_GUIDE)), ("crypto", ["index", *_CRYPTO])):
            _lines(paper["date"], {n: (1000 * values[n]).tolist() for n in group if n in names},
                   "Value of $1,000", f"paper_{key}")
    last = values.ffill().iloc[-1]
    _table([{"Strategy": _name(n), "$1,000 is now": f"${1000 * last[n]:,.2f}", "Change": _pct(last[n] - 1, 2),
             "Compared with index": "—" if n == "index" or "index" not in last else
             f"{(last[n] - last['index']) * 100:+.2f} pts"} for n in names])
    st.caption(f"Since {paper['started']}, after trading costs. Give it at least several months: a few "
               "weeks say almost nothing.")


def render(client: APIClient) -> None:
    st.header("Strategies")
    try:
        report = client.strategies()
    except Exception as exc:
        logger.error("Cannot load strategies: %s", exc)
        st.error("Cannot load strategies.")
        return
    if report is None:
        st.info("Not ready yet. The first update runs shortly after the API starts, or use "
                "**Update now** under Top picks.")
        return
    views = {"Guide": _guide, "Summary": _summary, "Compare": _compare, "What to hold": _holdings,
             "Valuation": _valuation, "Crypto": _crypto, "Build a mix": _mix, "Paper results": _paper}
    for tab, view in zip(st.tabs(list(views)), views.values()):
        with tab:
            view(report)
    st.caption(f"Prices of {report['bar_at']}. For research, not financial advice.")
