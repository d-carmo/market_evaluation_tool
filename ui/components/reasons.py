"""Shows why the model ranks a stock where it does."""
from __future__ import annotations

from collections import Counter

import streamlit as st

_THEMES = {"high": "far from their one-year high", "year": "their move over the past year",
           "half_year": "their 6-month move", "quarter": "their 3-month move", "month": "their move in the past month",
           "week": "their move in the past week", "swings": "how much they swing", "earnings": "their earnings reports"}


def main_reasons(reasons: dict | None, most: int = 2) -> str:
    """The strongest reasons for a stock, in one line."""
    texts = [r["text"] for r in (reasons or {}).get("for", [])[:most]]
    return "; ".join(texts) or "—"


def rank_change(rank: int, previous: int | None, compared: bool) -> str:
    """How a stock moved in the ranking since the one before."""
    if not compared:
        return "—"
    if previous is None:
        return "New"
    if previous == rank:
        return "Same"
    return f"{'▲' if rank < previous else '▼'} from {previous}"


def shared_theme(picks: list[dict]) -> str | None:
    """What most of the picks have in common, because then they are one bet rather than many."""
    top = Counter(r["factor"] for p in picks for r in (p["reasons"] or {}).get("for", [])[:2])
    common = [(name, n) for name, n in top.most_common(2) if n > len(picks) / 2]
    if not common:
        return None
    return " and ".join(f"{_THEMES.get(name, name)} ({n} of {len(picks)})" for name, n in common)


def render_reasons(picks: list[dict], key: str) -> None:
    """Reasons for and against one chosen stock."""
    explained = {p["ticker"]: p for p in picks if p["reasons"]}
    if not explained:
        st.caption("The reasons appear after the next update.")
        return
    with st.expander("Why was a stock picked?"):
        ticker = st.selectbox("Stock", list(explained), key=f"reasons_{key}")
        reasons = explained[ticker]["reasons"]
        columns = st.columns(2)
        for column, title, side in ((columns[0], "Moved it up", "for"), (columns[1], "Held it back", "against")):
            column.markdown(f"**{title}**")
            lines = [f"- {r['text']} ({r['share'] * 100:.0f}%)" for r in reasons[side]]
            column.markdown("\n".join(lines) or "Nothing that stands out.")
        st.caption("Read from the ranking model itself: what set this stock apart from the others, and how much of "
                   "the push in that direction each reason gave. The model learned from past prices "
                   "which traits went with slightly better results on average. This explains the choice; it does not "
                   "prove a rise.")
