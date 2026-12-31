#!/usr/bin/env python3
"""Collect business-news headlines into news.db, for later testing as a model input.

Run it yourself:
    python scripts/collect_news.py                          # the last 7 days
    python scripts/collect_news.py --from 2017-01           # backfill to today
    python scripts/collect_news.py --sources cnn --from 2020-01 --to 2020-12

Only sitemaps and RSS feeds are read, never article pages. Dates and headlines come
from the article links. Before each request the site's robots.txt is checked for this
script's own name; anything it disallows is skipped and reported.

An automated script is a bot in the eyes of a website, whoever starts it. robots.txt
is not the whole story either: check that each site's terms of use allow this for you.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import httpx

USER_AGENT = "market-eval-news/1.0"
DELAY_SECONDS = 5.0
_ARTICLE_DATE = re.compile(r"/(20\d\d)[-/](\d\d)[-/](\d\d)/")

# {y}/{m} addresses are read once per month; "index" ones are searched for months.
SOURCES: dict[str, dict] = {
    "cnn": {"monthly": "https://www.cnn.com/sitemap/article/business/{y}/{m:02d}.xml"},
    "bloomberg": {
        "index": "https://www.bloomberg.com/sitemaps/news/index.xml",
        "recent": ["https://www.bloomberg.com/sitemaps/news/latest.xml",
                   "https://feeds.bloomberg.com/markets/news.rss"],
    },
    "yahoo": {"recent": ["https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC"]},
}


class NotAllowed(Exception):
    """robots.txt does not permit this address."""


class PoliteClient:
    """HTTP client that obeys robots.txt and waits between requests."""

    def __init__(self, client: httpx.Client, delay: float = DELAY_SECONDS) -> None:
        self._client = client
        self._delay = delay
        self._robots: dict[str, RobotFileParser] = {}
        self._last = 0.0

    def get(self, url: str) -> str:
        if not self._rules(url).can_fetch(USER_AGENT, url):
            raise NotAllowed(url)
        response = self._request(url)
        response.raise_for_status()
        return response.text

    def _rules(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self._robots:
            rules = RobotFileParser()
            response = self._request(f"{host}/robots.txt")
            if response.status_code in (404, 410):
                rules.parse([])                      # no rules published
            elif response.status_code == 200:
                rules.parse(response.text.splitlines())
            else:
                rules.disallow_all = True            # unclear, so stay out
            self._robots[host] = rules
        return self._robots[host]

    def _request(self, url: str) -> httpx.Response:
        time.sleep(max(0.0, self._last + self._delay - time.monotonic()))
        try:
            return self._client.get(url)
        finally:
            self._last = time.monotonic()


def article_links(xml: str) -> list[str]:
    """Every <loc> (sitemap) or <link> (RSS) in a document."""
    root = ElementTree.fromstring(xml.encode())
    return [e.text.strip() for e in root.iter()
            if e.tag.rsplit("}", 1)[-1] in ("loc", "link") and e.text and e.text.strip()]


def parse_article(url: str) -> tuple[date, str] | None:
    """(publication date, headline) from a dated article link, or None."""
    match = _ARTICLE_DATE.search(url)
    if not match:
        return None
    try:
        day = date(*map(int, match.groups()))
    except ValueError:
        return None
    words = [p for p in url[match.end():].split("?")[0].split("/") if p]
    words = [w for w in words if w not in ("index.html", "index")]
    headline = re.sub(r"\.html?$", "", words[-1]).replace("-", " ") if words else ""
    return (day, headline) if headline else None


def months(start: date, end: date) -> list[tuple[int, int]]:
    span = range(start.year * 12 + start.month - 1, end.year * 12 + end.month)
    return [(n // 12, n % 12 + 1) for n in span]


def addresses(source: dict, client: PoliteClient, start: date, end: date) -> list[str]:
    """The sitemaps and feeds of one source that cover the period."""
    wanted = months(start, end)
    found = [source["monthly"].format(y=y, m=m) for y, m in wanted] if "monthly" in source else []
    if end >= date.today() - timedelta(days=2):
        found += source.get("recent", [])
    if "index" in source:
        dated = re.compile(r"(20\d\d)[-/](\d{1,2})(?!\d)")
        for link in article_links(client.get(source["index"])):
            match = dated.search(link)
            if match and (int(match[1]), int(match[2])) in wanted:
                found.append(link)
    return found


def collect(names: list[str], start: date, end: date, client: PoliteClient,
            db: sqlite3.Connection) -> dict[str, int]:
    """Store headlines dated within [start, end]. Returns new rows per source."""
    db.execute("""CREATE TABLE IF NOT EXISTS headlines (
        url TEXT PRIMARY KEY, source TEXT NOT NULL, published DATE NOT NULL, headline TEXT NOT NULL)""")
    db.execute("CREATE TABLE IF NOT EXISTS done (address TEXT PRIMARY KEY)")
    added = dict.fromkeys(names, 0)
    this_month = date.today().replace(day=1)
    for name in names:
        try:
            todo = addresses(SOURCES[name], client, start, end)
        except (NotAllowed, httpx.HTTPError, ElementTree.ParseError) as exc:
            print(f"{name}: skipped index: {_reason(exc)}")
            todo = SOURCES[name].get("recent", [])
        for address in todo:
            if db.execute("SELECT 1 FROM done WHERE address = ?", (address,)).fetchone():
                continue
            try:
                links = article_links(client.get(address))
            except (NotAllowed, httpx.HTTPError, ElementTree.ParseError) as exc:
                print(f"{name}: skipped {address}: {_reason(exc)}")
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 429):
                    print(f"{name}: the site is refusing requests, stopping this source")
                    break
                continue
            parsed = [(u, parse_article(u)) for u in links]
            rows = [(u, name, p[0].isoformat(), p[1]) for u, p in parsed if p]
            before = db.total_changes
            db.executemany("INSERT OR IGNORE INTO headlines VALUES (?, ?, ?, ?)",
                           [r for r in rows if start.isoformat() <= r[2] <= end.isoformat()])
            added[name] += db.total_changes - before
            # A finished month that was wanted in full never needs reading again.
            dates = [r[2] for r in rows]
            if dates and max(dates) < this_month.isoformat() and min(dates) >= start.isoformat() \
                    and max(dates) <= end.isoformat():
                db.execute("INSERT OR IGNORE INTO done VALUES (?)", (address,))
            db.commit()
            print(f"{name}: {address}: {len(rows)} dated links")
    return added


def _reason(exc: Exception) -> str:
    return "not permitted by robots.txt" if isinstance(exc, NotAllowed) else str(exc).splitlines()[0]


def _day(text: str, last: bool = False) -> date:
    if len(text) == 10:
        return date.fromisoformat(text)
    first = date.fromisoformat(f"{text}-01")
    return (first + timedelta(days=32)).replace(day=1) - timedelta(days=1) if last else first


def main() -> None:
    p = argparse.ArgumentParser(description="Collect business-news headlines into news.db")
    p.add_argument("--from", dest="start", help="YYYY-MM or YYYY-MM-DD (default: 7 days ago)")
    p.add_argument("--to", dest="end", help="YYYY-MM or YYYY-MM-DD (default: today)")
    p.add_argument("--sources", default=",".join(SOURCES), help="comma-separated")
    p.add_argument("--db", type=Path, default=Path("news.db"))
    args = p.parse_args()

    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    unknown = set(names) - set(SOURCES)
    if unknown:
        p.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    end = min(_day(args.end, last=True), date.today()) if args.end else date.today()
    start = _day(args.start) if args.start else end - timedelta(days=7)

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True) as http, \
            sqlite3.connect(args.db) as db:
        added = collect(names, start, end, PoliteClient(http), db)
        print("New headlines:", added)
        for row in db.execute("SELECT source, count(*), min(published), max(published) "
                              "FROM headlines GROUP BY source"):
            print("  %s: %d stored, %s to %s" % row)


if __name__ == "__main__":
    main()
