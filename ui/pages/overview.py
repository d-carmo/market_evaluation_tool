"""Overview page: all tickers latest predictions dashboard."""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from ui.formatting import display_price, range_text, trend_and_probability

from ui.api_client import APIClient

logger = logging.getLogger(__name__)


def stock_views(client: APIClient) -> tuple[dict[str, str], dict[str, str]]:
    """Place in the 7-day ranking and valuation per ticker, where there is one."""
    try:
        week = next((s for s in client.suggestions() if s["horizon_days"] == 7), None)
        report = client.strategies()
    except Exception as exc:
        logger.error("Cannot load the stock views: %s", exc)
        return {}, {}
    companies = report["companies"] if report else []
    ranks = {}
    if week:
        ranked = {c["ticker"] for c in companies if c["in_index"]}    # others are never picks
        ranks = {r["ticker"]: f"{r['rank']} of {week['n_ranked']}"
                 for r in week["suggestions"] if r["ticker"] in ranked}
    return ranks, {c["ticker"]: c["valuation"] for c in companies if c["valuation"] != "Unknown"}


def _load_setups(client: APIClient) -> list[dict]:
    try:
        return client.ticker_setups()
    except Exception as exc:
        logger.error("Cannot load the setup progress: %s", exc)
        return []


def _setup_progress(client: APIClient) -> None:
    """How far newly added tickers are, updated until they are ready."""
    def show() -> None:
        setups = _load_setups(client)
        watched = st.session_state.setdefault("setup_watched", set())
        watched.update(s["symbol"] for s in setups if s["state"] != "done")
        for s in setups:
            if s["symbol"] not in watched:
                continue       # finished before this page was opened
            box = {"done": st.success, "failed": st.warning}.get(s["state"], st.info)
            box(f"**{s['symbol']}** · {s['message']}")
        seen = {s["symbol"]: s["message"] for s in setups}
        changed = st.session_state.get("setup_seen", seen) != seen
        st.session_state["setup_seen"] = seen
        if changed:
            st.rerun()     # the table below has something new to show

    busy = any(s["state"] in ("waiting", "running") for s in _load_setups(client))
    st.fragment(show, run_every=5 if busy else None)()


def render(client: APIClient) -> None:
    st.header("Market Overview")

    # ── Ticker management ────────────────────────────────────────────────────
    try:
        tickers: list[dict] = client.get_tickers()
    except Exception as exc:
        logger.error("Failed to fetch tickers: %s", exc)
        st.error("Cannot connect to the API. Make sure the API server is running.")
        return

    with st.expander("Manage Tickers", expanded=not tickers):
        col_sym, col_btn = st.columns([3, 1])
        with col_sym:
            new_sym = st.text_input("Add ticker", placeholder="e.g. NVDA or BTC-USD",
                                    key="add_ticker_input")
        with col_btn:
            st.write("")  # vertical alignment
            if st.button("Add", key="add_ticker_btn") and new_sym.strip():
                try:
                    client.add_ticker(new_sym.strip().upper())
                    st.success(f"{new_sym.strip().upper()} added.")
                    st.rerun()
                except Exception as exc:
                    logger.error("Failed to add ticker %s: %s", new_sym, exc)
                    st.error("Failed to add ticker. Check the symbol and try again.")

        if tickers:
            st.caption("Active tickers — click Remove to deactivate")
            for t in sorted(tickers, key=lambda x: x["symbol"]):
                c1, c2, c3 = st.columns([2, 2, 1])
                c1.write(t["symbol"])
                c2.write(t["market_type"])
                if c3.button("Remove", key=f"rm_{t['symbol']}"):
                    try:
                        client.remove_ticker(t["symbol"])
                        st.success(f"{t['symbol']} removed.")
                        st.rerun()
                    except Exception as exc:
                        logger.error("Failed to remove ticker %s: %s", t["symbol"], exc)
                        st.error("Failed to remove ticker.")
        else:
            st.info("No tickers yet. Add one above.")

    _setup_progress(client)
    st.divider()

    # ── Controls ─────────────────────────────────────────────────────────────
    ticker_syms = [t["symbol"] for t in sorted(tickers, key=lambda x: x["symbol"])]

    col_refresh, col_sym, col_run, col_all = st.columns([1, 2, 1, 1])
    with col_refresh:
        if st.button("Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with col_sym:
        analyze_sym = (
            st.selectbox("Ticker", [""] + ticker_syms,
                         label_visibility="collapsed", key="analyze_select")
            if ticker_syms else None
        )
    with col_run:
        run_one = st.button("Analyze", use_container_width=True,
                            disabled=not analyze_sym)
    with col_all:
        run_all = st.button("Analyze All", use_container_width=True,
                            disabled=not ticker_syms)

    if run_one and analyze_sym:
        with st.spinner(f"Analyzing {analyze_sym}…"):
            try:
                client.analyze(analyze_sym)
                st.success(f"{analyze_sym} analyzed.")
                st.rerun()
            except Exception as exc:
                logger.error("Analysis failed for %s: %s", analyze_sym, exc)
                st.error("Analysis failed. Check the ticker symbol and try again.")

    if run_all and ticker_syms:
        prog = st.progress(0, text="Analyzing tickers…")
        errors = []
        for i, sym in enumerate(ticker_syms):
            try:
                client.analyze(sym)
            except Exception as exc:
                logger.error("Analysis failed for %s: %s", sym, exc)
                errors.append(sym)
            prog.progress((i + 1) / len(ticker_syms), text=f"Analyzed {sym}")
        prog.empty()
        if errors:
            st.warning(f"Failed for: {', '.join(errors)}")
        else:
            st.success(f"All {len(ticker_syms)} tickers analyzed.")
        st.rerun()

    st.divider()

    # ── Predictions table ─────────────────────────────────────────────────────
    if not tickers:
        st.info("Add tickers above to get started.")
        return

    try:
        predictions = client.list_predictions()
    except Exception as exc:
        logger.error("Failed to load predictions: %s", exc)
        st.error("Failed to load predictions from the API.")
        return

    if not predictions:
        st.info("No predictions yet. Use 'Run Analysis' above to generate forecasts.")
        return

    # Fetch accuracy summaries for all tickers that have predictions
    pred_tickers = list({p["ticker"] for p in predictions})
    acc_map: dict[str, dict[int, float | None]] = {}
    up_map: dict[str, dict[int, float | None]] = {}
    for sym in pred_tickers:
        try:
            summaries = client.accuracy_summary(sym)
            acc_map[sym] = {s["horizon_days"]: s["direction_accuracy_pct"] if s["n_evaluated"] > 0 else None
                            for s in summaries}
            up_map[sym] = {s["horizon_days"]: s.get("always_up_accuracy_pct") for s in summaries}
        except Exception:
            acc_map[sym] = {}

    def _pct(value: float | None) -> str:
        return f"{value:.1f}%" if value is not None else "—"

    signals, valuations = stock_views(client)
    rows = []
    for p in predictions:
        sym = p["ticker"]
        parts = [(p[f"{n}_horizon"], n) for n in ("short", "long", "extended") if p.get(f"{n}_horizon")]
        acc, up = acc_map.get(sym, {}), up_map.get(sym, {})
        row = {
            "Ticker": sym,
            "Type": p["market_type"],
            "7-day ranking": signals.get(sym, "—"),
            "Valuation": valuations.get(sym, "—"),
            "Current $": display_price(p["current_price"]),
        }
        for h, n in parts:
            row[f"{h}d trend"], row[f"{h}d probability"] = trend_and_probability(p.get(f"{n}_chance_up"))
        for h, n in parts:
            row[f"{h}d usual range"] = range_text(p[f"{n}_low"], p[f"{n}_high"])
        for h, _ in parts:
            row[f"{h}d model accuracy"] = _pct(acc.get(h))
            row[f"{h}d Always-UP"] = _pct(up.get(h))
        rows.append({
            **row,
            "Indicator signal": p["action"],
            "Indicator score": round(p["composite_score"], 3),
            "Model": p["model_used"],
            "Generated": p["generated_at"][:16],
        })

    df = pd.DataFrame(rows)

    def _style_cell(val, col: str) -> str:
        if col.endswith("trend"):
            return {"UP": "color: #00c853", "DOWN": "color: #d50000"}.get(val, "")
        return ""

    styled = df.style.apply(
        lambda col: [_style_cell(v, col.name) for v in col], axis=0
    )
    selection = st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    st.caption("**Trend:** the likelier direction. **Probability:** how likely that direction is, from how "
               "often this ticker and its market rose over as many days before; 50% is a coin toss. Neither "
               "looks at news or recent moves. For stocks the probabilities held up on average in testing; "
               "for crypto the trend was right only about half the time. A dash means the forecast is older than these "
               "columns. **Usual range:** about 4 in 5 outcomes end inside it, given how much the price moves "
               "now. It shows risk, not direction. **7-day ranking:** place among S&P 500 stocks; the "
               "best 20 are under Top picks, with how far to trust them. **Valuation** is explained "
               "under Strategies. **Model accuracy** is how often the price models' own past calls, listed "
               "under Forecasts, were right; compare it with **Always-UP**, what saying \"up\" every time would have scored. **Indicator "
               "signal** is not advice: past signals did no better than the ticker's average.")
    made = sorted(p["generated_at"][:16].replace("T", " ") for p in predictions)
    st.caption(f"Forecasts made between {made[0]} and {made[-1]} UTC.")
    selected_rows = selection.selection.get("rows", [])
    if selected_rows:
        clicked_ticker = df.iloc[selected_rows[0]]["Ticker"]
        st.session_state["selected_ticker"] = clicked_ticker
        st.session_state["current_page"] = "Forecasts"
        st.rerun()
