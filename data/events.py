"""Dated events from `market_events.csv`: Fed meetings, US report days and crypto launches."""
from __future__ import annotations

import html
import logging
import re
from pathlib import Path

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

EVENTS_FILE = Path(__file__).parent.parent / "market_events.csv"
_RATE_CHANGES = "https://www.federalreserve.gov/monetarypolicy/openmarket.htm"
_FIRST_RATE = 3.0       # middle of the Fed's rate before the first change in the file
KINDS = ("fed", "fed_unscheduled", "jobs", "inflation", "launch")


def load_events(path: Path = EVENTS_FILE) -> pd.DataFrame:
    """Events by date: date, kind, name, ticker, change (hundredths of a point, NaN if not known)."""
    rows = pd.read_csv(path, comment="#", skip_blank_lines=True, parse_dates=["date"])
    unknown = set(rows["kind"]) - set(KINDS)
    if unknown:
        raise ValueError(f"{path.name}: unknown kind {', '.join(map(str, sorted(unknown, key=str)))}")
    rows["change"] = pd.to_numeric(rows["change"])
    return rows.sort_values("date", ignore_index=True)


def fill_decisions(events: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Add the outcome of past meetings that have none yet, read from the Fed's website.

    An outcome that cannot be read stays unknown; it is never assumed to be "no change".
    """
    # The new rate is listed the day after the meeting
    waiting = events["kind"].eq("fed") & events["change"].isna() & (events["date"] < today - pd.Timedelta(days=1))
    if not waiting.any():
        return events
    try:
        page = httpx.get(_RATE_CHANGES, timeout=30, follow_redirects=True)
        page.raise_for_status()
        changes = parse_rate_changes(page.text)
    except httpx.HTTPError as exc:
        logger.warning("Cannot read the Fed's rate changes: %s", exc)
        return events
    if not changes:
        logger.warning("The Fed's list of rate changes was not understood")
        return events
    events = events.copy()
    for i in events.index[waiting]:
        day = events.at[i, "date"]
        events.at[i, "change"] = next(
            (v for d, v in changes.items() if 0 <= (d - day).days <= 1), 0.0)
    return events


def parse_rate_changes(page: str) -> dict[pd.Timestamp, float]:
    """Effective date -> change in hundredths of a point, from the Fed's table."""
    parts = re.split(r"<h[3-5][^>]*>\s*(?:<a[^>]*>\s*</a>)?\s*((?:19|20)\d\d)\s*(?:</a>)?\s*</h[3-5]>", page)
    out = {}
    for year, table in zip(parts[1::2], parts[2::2]):
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
            cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                     for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
            if len(cells) < 4 or not re.match(r"[A-Z][a-z]+ \d+", cells[0]):
                continue
            up, down = (float(m[-1]) if (m := re.findall(r"\d+", c)) else 0.0 for c in cells[1:3])
            out[pd.Timestamp(f"{cells[0].rstrip('*')} {year}")] = up - down
    return out


def rate_level(events: pd.DataFrame) -> pd.Series:
    """Middle of the Fed's rate from each decision on, in percent."""
    changes = events[events["kind"].isin(["fed", "fed_unscheduled"])].dropna(subset=["change"])
    return _FIRST_RATE + changes.groupby("date")["change"].sum().cumsum() / 100
