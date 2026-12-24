"""The figures tool: reads a question about the expenditure tables and runs one read-only query.

There is no free SQL. A question becomes a Request (metric, countries, years, operation), the query
is built from it with bound parameters, and the database file is opened read-only.
"""

import re
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache

from defence_research import config
from defence_research.sources import TOTALS

ALIASES = {
    "United States": r"\bU\.?S\.?A?\.?(?!\w| dollar)|\bAmerica\b",
    "United Kingdom": r"\bU\.?K\.?\b|\b(Great )?Britain\b",
    "Türkiye": r"\bTurkey\b|\bTurkiye\b",
    "Slovak Republic": r"\bSlovakia\b",
    "Czechia": r"\bCzech Republic\b",
    "NATO Europe and Canada": r"\bEuropean Allies and Canada\b|\bEurope and Canada\b",
    "NATO Total": r"\bNATO as a whole\b|\bthe (whole|entire) Alliance\b|\ball Allies together\b"
    r"|\bAllies combined\b|\bNATO[- ]wide\b",
}
# Countries in the tables that joined after 2014 (notes to Table 2). Earlier they are not counted.
MEMBER_SINCE = {"Montenegro": 2017, "North Macedonia": 2020, "Finland": 2023, "Sweden": 2024}

# The first pattern that matches decides.
METRIC_PATTERNS = [
    ("equipment_share", r"equipment"),
    ("infrastructure_share", r"infrastructure"),
    ("personnel_share", r"personnel.*(share|percent|%)|(share|percent|%).*personnel"),
    ("personnel", r"personnel|troops|soldiers|armed forces"),
    ("gdp_per_capita", r"GDP per (capita|person|head)"),
    ("spending_per_capita", r"per (capita|person|head|inhabitant)"),
    ("real_change", r"real (change|growth|increase)|in real terms|annual change"),
    ("share_of_gdp", r"(share|percent\w*|%|part) of GDP|of (its|their|the|national) GDP"),
    ("share_of_gdp", r"GDP share|share of (its|their|the)? ?(economy|national income)"),
    ("share_of_gdp", r"guideline|spending (target|pledge|commitment)"),
    ("gdp_current", r"\bGDP\b"),
    ("national_currency", r"national currency|own currency"),
    ("usd_2021", r"2021 prices|constant prices|adjusted for inflation"),
    ("share_of_gdp", r"\d\s?(%|per ?cent)"),
    ("usd_current", r"spen[dt]|expenditure|dollars|budget"),
]  # fmt: skip
# What a sentence with the guideline for a metric says.
KEYWORDS = {"share_of_gdp": "GDP|Gross Domestic Product", "equipment_share": "equipment"}

NUMBER = r"(#\d|\d+(?:\.\d+)?)"
AT_LEAST = r"at least|or more|minimum|reach|met\b|meet|achiev|fulfil"
ABOVE = r"above|more than|over|exceed|higher than"
BELOW = r"below|under|less than|short of|not (?:yet )?(?:reach|me+t)|fail|lower than|miss"


class NoData(Exception):
    """The question is not about these tables, or the tables do not have the number."""


@dataclass
class Request:
    metric: str
    countries: list[str]
    years: list[int]
    operation: str = "values"  # values | count | list | highest | lowest | average
    compare: str = ""  # ">=", ">" or "<"
    threshold: float | str | None = None  # a number, or "#1": the result of step 1


@dataclass
class Result:
    request: Request
    text: str
    value: float | None
    rows: list[tuple] = field(default_factory=list)  # (metric, country, year, value)


@lru_cache(maxsize=1)
def connection() -> sqlite3.Connection:
    uri = f"{(config.DATA / 'figures.sqlite').as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


@lru_cache(maxsize=1)
def _countries() -> list[str]:
    return [c for (c,) in connection().execute("SELECT DISTINCT country FROM figures ORDER BY 1")]


def last_year() -> int:
    return connection().execute("SELECT MAX(year) FROM figures").fetchone()[0]


def label(metric: str) -> str:
    query = "SELECT label FROM metrics WHERE metric = ?"
    return connection().execute(query, (metric,)).fetchone()[0]


def find_countries(text: str) -> list[str]:
    found = {}
    # Totals first: "European Allies and Canada" is one group and does not name Canada.
    for country in sorted(_countries(), key=lambda c: c not in TOTALS):
        pattern = rf"\b{re.escape(country)}\b"
        if country in ALIASES:
            pattern += f"|{ALIASES[country]}"
        if match := re.search(pattern, text):
            found[country] = match.start()
            if country in TOTALS:
                text = re.sub(pattern, lambda m: " " * len(m[0]), text)
    return sorted(found, key=found.get)


def find_metric(text: str) -> str | None:
    return next((m for m, p in METRIC_PATTERNS if re.search(p, text, re.I)), None)


def parse(question: str) -> Request:
    metric = find_metric(question)
    if metric is None:
        raise NoData("no figure in the tables matches this question")
    years = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b(?! prices)", question)]
    countries = find_countries(question)

    group = re.search(r"\b(allies|ally|countries|country|members?|nations?|who)\b", question, re.I)
    compare, threshold = "", None
    counting = not countries and not metric.startswith("personnel")
    counting = counting and re.search(
        r"how many(?! (percentage|points|dollars|US|million|billion))", question, re.I
    )
    if group or countries or counting:
        for sign, words in (("<", BELOW), (">", ABOVE), (">=", AT_LEAST)):
            if re.search(words, question, re.I):
                compare = sign
                break
    if counting:
        compare = compare or ">="
    if compare:
        numbers = re.findall(
            rf"{NUMBER}\s?(?:%|per ?cent)?", re.sub(r"\b(19|20)\d\d\b", "", question)
        )
        threshold = next((n if n[0] == "#" else float(n) for n in numbers), None)
        if "or more" in question and threshold is not None:
            compare = ">="

    operation = "values"
    several = len(countries) != 1  # none named: all Allies; two or more: among these
    if counting:
        operation = "count"
    elif re.search(r"\b(highest|most|largest|biggest|top)\b", question, re.I) and several:
        operation = "highest"
    elif re.search(r"\b(lowest|least|smallest)\b", question, re.I) and several and not compare:
        operation = "lowest"
    elif re.search(r"\b(average|mean)\b", question, re.I) and not countries:
        operation = "average"
    elif compare and not countries:
        operation = "list"
    yes_or_no = re.match(r"\W*(did|does|do|was|were|is|are|has|have)\b", question, re.I)
    if operation == "values" and threshold is None and not yes_or_no:
        compare = ""  # "what share did Spain reach" asks for the value, not for a comparison
    if operation == "values" and not countries:
        raise NoData("no Ally from the tables is named in the question")
    return Request(metric, countries, years or [last_year()], operation, compare, threshold)


def readable(question: str) -> bool:
    try:
        return bool(parse(question))
    except NoData:
        return False


def run(request: Request) -> Result:
    db = connection()
    label, unit = db.execute(
        "SELECT label, unit FROM metrics WHERE metric = ?", (request.metric,)
    ).fetchone()
    marks = ", ".join("?" * len(request.years))
    rows = db.execute(
        f"SELECT country, year, value, estimate FROM figures WHERE metric = ? AND year IN ({marks})"
        " ORDER BY country, year",
        (request.metric, *request.years),
    ).fetchall()
    if request.countries:
        rows = [r for r in rows if r[0] in request.countries]
        rows.sort(key=lambda r: (request.countries.index(r[0]), request.years.index(r[1])))
        missing = {(c, y) for c in request.countries for y in request.years} - {r[:2] for r in rows}
        if missing:
            raise NoData("not in the tables: " + ", ".join(f"{c} {y}" for c, y in sorted(missing)))
    else:
        rows = [r for r in rows if r[0] not in TOTALS and r[1] >= MEMBER_SINCE.get(r[0], 0)]
        if not rows:
            raise NoData(f"the tables have no figures for {request.years[0]}")
    used = [(request.metric, *r[:3]) for r in rows]
    group = "countries" if request.countries else "Allies"

    def show(value: float) -> str:
        return f"{value:,.2f}%" if unit == "%" else f"{value:,.10g} {unit}"

    def when(row) -> str:
        return f"{row[1]} (estimate)" if row[3] else str(row[1])

    values = [r[2] for r in rows]
    if request.operation == "values":
        text = "; ".join(f"{r[0]}, {when(r)}: {show(r[2])}" for r in rows)
        if request.compare and request.threshold is not None:
            passed = [_compare(r[2], request) for r in rows]
            words = {">=": "at least", ">": "above", "<": "below"}[request.compare]
            verdict = ["no", "yes"][all(passed)]
            text += f"; {words} {request.threshold:g}{'%' if unit == '%' else ''}: {verdict}"
        return Result(request, f"{label}: {text}", values[-1] if len(values) == 1 else None, used)

    year = when(rows[0])
    if request.operation in ("count", "list"):
        hits = [r for r in rows if _compare(r[2], request)]
        words = {">=": "at or above", ">": "above", "<": "below"}[request.compare]
        fewer, name = min(
            (hits, "these"),
            ([r for r in rows if r not in hits], "the others"),
            key=lambda x: len(x[0]),
        )
        text = f"{len(hits)} of {len(rows)} Allies in the table were {words} {request.threshold:g}"
        text += f"{'%' if unit == '%' else ' ' + unit} in {year}"
        shown = hits if request.operation == "list" else fewer
        if shown and len(shown) <= 12:
            title = "these" if request.operation == "list" else name
            text += f"; {title}: " + ", ".join(f"{r[0]} ({show(r[2])})" for r in shown)
        return Result(request, f"{label}: {text}", float(len(hits)), used)
    if request.operation == "average":
        mean = sum(values) / len(values)
        text = f"unweighted average of {len(rows)} Allies in {year}: {show(round(mean, 2))}"
        return Result(request, f"{label}: {text}", round(mean, 2), used)
    best = (max if request.operation == "highest" else min)(rows, key=lambda r: r[2])
    text = f"{request.operation} of {len(rows)} {group} in {year}: {best[0]}, {show(best[2])}"
    return Result(request, f"{label}: {text}", best[2], used)


def _compare(value: float, request: Request) -> bool:
    limit = request.threshold
    return {">=": value >= limit, ">": value > limit, "<": value < limit}[request.compare]
