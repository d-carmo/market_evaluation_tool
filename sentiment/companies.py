"""Match news headlines to companies by name.

Names come from `sentiment/company_names.csv` (ticker, name). A one-word name that is
also an ordinary word only counts in its full form: "Visa Inc", not "visa".
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

NAMES_FILE = Path(__file__).parent / "company_names.csv"

_LEGAL = {"inc", "corp", "corporation", "company", "companies", "co", "ltd", "plc", "group",
          "holdings", "holding", "the", "incorporated", "limited", "nv", "sa", "international"}
# Usually left out by headline writers: "Micron" for "Micron Technology"
_DROPPABLE = {"technology", "technologies", "pharmaceuticals", "financial", "platforms", "industries",
              "laboratories", "petroleum", "athletica", "worldwide", "enterprises", "brands", "stores",
              "energy", "resources", "systems", "communications", "semiconductor", "semiconductors",
              "motor", "motors", "materials", "therapeutics", "wholesale", "services", "software",
              "interactive", "entertainment", "networks", "scientific", "foods", "sciences"}
_ORDINARY = set("""
advanced applied forum unity ross vulcan diamondback alliant mara workday  arch assured automatic boston capital charter church
consolidated delta discovery electronic extra first fifth fair general
huntington live marathon marsh martin mid molson monster norfolk northern
northrop old on packaging parker philip pinnacle raymond republic simon skyworks
smurfit solar southwest stanley state super take texas thermo tractor union universal
valero warner waste west western
abbott align american apa assurant atmos ball block bloom booking carnival cboe cf
cincinnati citizens cme cms coherent comfort constellation cooper corning dominion dover dow duke
edison emcor eqt everest expand ferguson flex fox franklin gap general hartford host key
keysight linde loews masco match mccormick news nasdaq paper pool ppl principal progressive
prudential public realty regions rocket roper southern steris sun target travelers tyler vertex
visa waters williams yum zebra snap crown quest global first united national trade
""".split())
# Names the press uses that differ from the registered one.
_EXTRA = {
    "GOOGL": ["google"], "META": ["facebook", "instagram", "whatsapp"], "JPM": ["jpmorgan", "jp morgan"],
    "GS": ["goldman"], "BAC": ["bofa"], "C": ["citi"], "XOM": ["exxon"], "DIS": ["disney"],
    "GM": ["gm"], "T": ["at t"], "JNJ": ["j j"], "LLY": ["eli lilly"], "LMT": ["lockheed"],
    "RTX": ["raytheon"], "TSM": ["tsmc"], "ASML": ["asml"], "SNOW": ["snowflake"],
    "SMCI": ["super micro"], "BRK-B": ["berkshire"], "MS": ["morgan stanley"], "F": ["ford"],
    "PG": ["p g", "procter"], "MAR": ["marriott"], "PLTR": ["palantir"], "MARA": ["marathon digital"],
    "RDDT": ["reddit"], "MCD": ["mcdonald s", "mcdonalds"], "BMY": ["bristol myers"],
    "GOOG": [], "FOXA": ["fox corp", "fox news"], "SLB": ["schlumberger"], "PUK": ["prudential plc"],
    "V": ["visa inc"], "TGT": ["target corp"], "DUK": ["duke energy"], "BKNG": ["booking holdings"],
}


def normalise(text: str) -> str:
    """Lower-case words separated by single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def aliases(ticker: str, name: str) -> set[str]:
    """Phrases that identify a company in a normalised headline."""
    full = normalise(re.sub(r"\(.*?\)", "", name))
    words = [w for w in full.split() if w not in _LEGAL]
    short = " ".join(words)
    found = {normalise(a) for a in _EXTRA.get(ticker, [])}
    if len(full.split()) > 1:
        found.add(full)
    if len(words) > 1 or (words and words[0] not in _ORDINARY and len(short) > 2):
        found.add(short)
    while len(words) > 1 and words[-1] in _DROPPABLE:
        words.pop()
        if len(words) > 1 or (words[0] not in _ORDINARY and len(words[0]) > 2):
            found.add(" ".join(words))
    return found


class CompanyMatcher:
    """Finds the tickers a headline mentions."""

    def __init__(self, names: dict[str, str]) -> None:
        self._phrases: dict[str, set[str]] = defaultdict(set)
        for ticker, name in names.items():
            for phrase in aliases(ticker, name):
                self._phrases[phrase].add(ticker)
        self._longest = max((len(p.split()) for p in self._phrases), default=0)

    @classmethod
    def from_file(cls, path: Path = NAMES_FILE) -> "CompanyMatcher":
        with path.open(newline="") as f:
            return cls({row["ticker"]: row["name"] for row in csv.DictReader(f)})

    def match(self, headline: str) -> set[str]:
        words = normalise(headline).split()
        found: set[str] = set()
        for size in range(1, self._longest + 1):
            for i in range(len(words) - size + 1):
                found |= self._phrases.get(" ".join(words[i:i + size]), set())
        return found
