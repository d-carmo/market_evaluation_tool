"""scripts/collect_news.py against simulated websites (no network)."""
from __future__ import annotations

import importlib.util
import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pytest

_spec = importlib.util.spec_from_file_location(
    "collect_news", Path(__file__).parents[1] / "scripts" / "collect_news.py")
news = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(news)

_NS = 'xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"'
_CNN = f"""<urlset {_NS}>
<url><loc>https://www.cnn.com/2020/03/25/business/stocks-rally-on-stimulus/index.html</loc></url>
<url><loc>https://www.cnn.com/2020/03/26/business/jobless-claims-soar</loc></url>
<url><loc>https://www.cnn.com/business/about</loc></url></urlset>"""


def _site(pages: dict[str, tuple[int, str]], seen: list[str]) -> news.PoliteClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        status, body = pages.get(str(request.url), (404, ""))
        return httpx.Response(status, text=body)
    return news.PoliteClient(httpx.Client(transport=httpx.MockTransport(handler)), delay=0)


def test_backfill_stores_headlines_once():
    page = "https://www.cnn.com/sitemap/article/business/2020/03.xml"
    seen: list[str] = []
    client = _site({page: (200, _CNN)}, seen)
    db = sqlite3.connect(":memory:")
    period = date(2020, 3, 1), date(2020, 3, 31)
    assert news.collect(["cnn"], *period, client, db) == {"cnn": 2}
    assert db.execute("SELECT published, headline FROM headlines ORDER BY 1").fetchall() == [
        ("2020-03-25", "stocks rally on stimulus"), ("2020-03-26", "jobless claims soar")]
    assert news.collect(["cnn"], *period, client, db) == {"cnn": 0}
    assert seen.count(page) == 1   # a finished month is not downloaded again


def test_partial_month_is_read_again_later():
    page = "https://www.cnn.com/sitemap/article/business/2020/03.xml"
    client = _site({page: (200, _CNN)}, [])
    db = sqlite3.connect(":memory:")
    assert news.collect(["cnn"], date(2020, 3, 26), date(2020, 3, 31), client, db) == {"cnn": 1}
    assert news.collect(["cnn"], date(2020, 3, 1), date(2020, 3, 31), client, db) == {"cnn": 1}


@pytest.mark.parametrize("robots", [(200, "User-agent: *\nDisallow: /"), (403, ""), (500, "")])
def test_disallowed_or_unclear_sites_are_never_read(robots, capsys):
    seen: list[str] = []
    client = _site({"https://www.cnn.com/robots.txt": robots}, seen)
    news.collect(["cnn"], date(2020, 3, 1), date(2020, 3, 31), client, sqlite3.connect(":memory:"))
    assert seen == ["https://www.cnn.com/robots.txt"]
    assert "not permitted by robots.txt" in capsys.readouterr().out


def test_stops_when_the_site_refuses():
    first = "https://www.cnn.com/sitemap/article/business/2020/01.xml"
    seen: list[str] = []
    client = _site({first: (429, "")}, seen)
    news.collect(["cnn"], date(2020, 1, 1), date(2020, 6, 30), client, sqlite3.connect(":memory:"))
    assert seen == ["https://www.cnn.com/robots.txt", first]


def test_index_is_searched_for_the_wanted_months():
    child = "https://www.bloomberg.com/sitemaps/news/2020-3.xml"
    index = (f"<sitemapindex {_NS}><sitemap><loc>{child}</loc></sitemap>"
             "<sitemap><loc>https://www.bloomberg.com/sitemaps/news/2020-12.xml</loc></sitemap></sitemapindex>")
    article = "https://www.bloomberg.com/news/articles/2020-03-09/stocks-plunge-as-oil-crashes"
    client = _site({news.SOURCES["bloomberg"]["index"]: (200, index),
                    child: (200, f"<urlset {_NS}><url><loc>{article}</loc></url></urlset>")}, [])
    db = sqlite3.connect(":memory:")
    assert news.collect(["bloomberg"], date(2020, 3, 1), date(2020, 3, 31), client, db) == {"bloomberg": 1}
    assert db.execute("SELECT headline FROM headlines").fetchone() == ("stocks plunge as oil crashes",)


def test_dates():
    assert news.months(date(2019, 11, 5), date(2020, 2, 1)) == [(2019, 11), (2019, 12), (2020, 1), (2020, 2)]
    assert news._day("2020-02", last=True) == date(2020, 2, 29)
