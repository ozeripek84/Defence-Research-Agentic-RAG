"""Download NATO's public texts and expenditure tables from nato.int and prepare them.

data/passages.jsonl  one numbered paragraph (or a part of a long one) per line
data/figures.sqlite  metric x country x year
Nothing that is downloaded is part of the repository.
"""

import hashlib
import json
import re
import sqlite3
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date

import yaml

from defence_research import config

MAX_WORDS = 180


@dataclass(frozen=True)
class Passage:
    id: str  # wales-2014/14 or wales-2014/14b
    document: str
    title: str
    date: str
    ref: str  # "paragraph 14", "Article 5"
    text: str
    url: str


def manifest() -> dict:
    listed = yaml.safe_load((config.DATA / "sources.yaml").read_text(encoding="utf-8"))
    for d in listed["documents"]:
        d["date"] = str(d["date"])
        d.setdefault("url", listed["base"] + d.get("path", ""))
    return listed


def download() -> None:
    """Fetch what is missing, one file per second."""
    raw = config.DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    log_file = raw / "retrieved.json"
    log = json.loads(log_file.read_text()) if log_file.exists() else {}
    listed = manifest()
    for item in [*listed["documents"], listed["figures"]]:
        target = raw / f"{item['id']}{_suffix(item['url'])}"
        if target.exists():
            continue
        request = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            target.write_bytes(response.read())
        log[item["id"]] = {"url": item["url"], "retrieved": date.today().isoformat()}
        log_file.write_text(json.dumps(log, indent=1))
        print(f"  {item['title']}")
        time.sleep(1)


def _suffix(url: str) -> str:
    return next((s for s in (".pdf", ".xlsx") if url.endswith(s)), ".html")


# --- texts -------------------------------------------------------------------------------------


def read_document(path) -> list[tuple[str, str]]:
    """[(reference, text), ...] in reading order."""
    if path.suffix == ".pdf":
        return _read_pdf(path)
    from bs4 import BeautifulSoup

    page = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    body = max(page.select("div.cmp-text__background-container"), key=lambda d: len(d.get_text()))
    parts, heading, numbered = [], "", 0
    for block in body.find_all(recursive=False):
        text = _clean(block.get_text(" "))
        if not text:
            continue
        if block.name in ("h2", "h3", "h4", "span"):
            heading = re.sub(r"^(Article \d+).*", r"\1", text)
            numbered = 0 if block.name in ("h2", "h3") else numbered
        elif block.name == "ol":
            number = int(block.get("start") or numbered + 1)
            for li in block.find_all("li", recursive=False):
                parts.append((_reference(heading, number), _clean(li.get_text(" "))))
                number += 1
            numbered = number - 1
        elif match := re.match(r"(\d+)\. (.+)", text):  # numbered by hand
            numbered = int(match[1])
            parts.append((f"paragraph {numbered}", match[2]))
        elif heading.startswith("Article") or not numbered:
            parts.append((heading or "introduction", text))
        else:  # continues the last numbered paragraph
            parts.append((parts[-1][0], text))
    return parts


def _reference(heading: str, number: int) -> str:
    annex = heading.startswith("Pledge")
    return f"{heading}, paragraph {number}" if annex else f"paragraph {number}"


def _read_pdf(path) -> list[tuple[str, str]]:
    import pypdf

    pages = [p.extract_text() for p in pypdf.PdfReader(path).pages]
    text = "\n".join(re.sub(r"^\s*\d+\s*\n", "", p) for p in pages)
    chunks = re.split(r"(?m)^(\d{1,2})\. (?=[A-Z])", text)
    parts, expected = [("preface", _clean(chunks[0]))], 1
    for number, body in zip(chunks[1::2], chunks[2::2], strict=True):
        if int(number) == expected:
            parts.append((f"paragraph {number}", _clean(body)))
            expected += 1
        else:
            parts[-1] = (parts[-1][0], f"{parts[-1][1]} {number}. {_clean(body)}")
    return parts


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()
    return re.sub(r" ([,.;:)])", r"\1", text)


def split_long(text: str) -> list[str]:
    pieces, words = [""], 0
    for sentence in re.split(r"(?<=[.;:!?])\s+", text):
        n = len(sentence.split())
        if words and words + n > MAX_WORDS:
            pieces.append("")
            words = 0
        pieces[-1] = f"{pieces[-1]} {sentence}".strip()
        words += n
    return pieces


def passages(listed: dict) -> list[Passage]:
    result = []
    for d in listed["documents"]:
        merged: dict[str, str] = {}
        for ref, text in read_document(config.DATA / "raw" / f"{d['id']}{_suffix(d['url'])}"):
            merged[ref] = f"{merged.get(ref, '')} {text}".strip()
        for ref, text in merged.items():
            key = re.sub(r"[^a-z0-9]+", "-", ref.lower().replace("paragraph ", "")).strip("-")
            pieces = split_long(text)
            for i, piece in enumerate(pieces):
                part = chr(97 + i) if len(pieces) > 1 else ""
                result.append(
                    Passage(
                        f"{d['id']}/{key}{part}",
                        d["id"],
                        d["title"],
                        d["date"],
                        ref,
                        piece,
                        d["url"],
                    )
                )
    return result


def fingerprint(items: list[Passage], document: str) -> str:
    text = "\n".join(p.text for p in items if p.document == document)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# --- figures -----------------------------------------------------------------------------------

# (sheet, which of its year tables) -> metric, label, unit
METRICS = {
    ("Table 1", 0): ("national_currency", "defence expenditure, national currency", "million"),
    ("Table 2", 0): ("usd_current", "defence expenditure, current prices", "million US dollars"),
    ("Table 2", 1): ("usd_2021", "defence expenditure, 2021 prices", "million US dollars"),
    ("Table 3", 0): ("share_of_gdp", "defence expenditure as a share of GDP", "%"),
    ("Table 3", 1): ("real_change", "annual real change of defence expenditure", "%"),
    ("Table 5", 0): ("gdp_current", "GDP, current prices", "million US dollars"),
    ("Table 5", 1): ("gdp_2021", "GDP, 2021 prices", "million US dollars"),
    ("Table 6", 0): ("gdp_per_capita", "GDP per capita, 2021 prices", "thousand US dollars"),
    ("Table 6", 1): ("spending_per_capita", "defence expenditure per capita", "US dollars"),
    ("Table 7", 0): ("personnel", "military personnel", "thousand"),
    ("Table 8a", 0): ("equipment_share", "equipment share of defence expenditure", "%"),
    ("Table 8a", 1): ("personnel_share", "personnel share of defence expenditure", "%"),
    ("Table 8b", 0): ("infrastructure_share", "infrastructure share of defence expenditure", "%"),
    ("Table 8b", 1): ("other_share", "other share of defence expenditure", "%"),
}
TOTALS = ("NATO Europe and Canada", "NATO Total")


def read_figures(path) -> list[tuple]:
    """[(metric, country, year, value, estimate), ...]"""
    import openpyxl

    rows = []
    for sheet in openpyxl.load_workbook(path, data_only=True):
        years, index = [], -1
        for first, *cells in sheet.iter_rows(values_only=True):
            if not first and 2014 in cells:
                years, index = cells, index + 1
            elif first and years and (sheet.title, index) in METRICS:
                metric = METRICS[sheet.title, index][0]
                country = re.sub(r"\*| \(.*\)", "", str(first)).strip()
                for year, value in zip(years, cells, strict=True):
                    if isinstance(value, int | float):
                        number = int(str(year).rstrip("e"))
                        rows.append((metric, country, number, value, str(year).endswith("e")))
    return rows


def write_figures(rows: list[tuple], target) -> None:
    target.unlink(missing_ok=True)
    db = sqlite3.connect(target)
    with db:
        db.execute(
            "CREATE TABLE metrics (metric TEXT PRIMARY KEY, label TEXT, unit TEXT, source TEXT)"
        )
        db.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?, ?)",
            [(m, label, unit, sheet) for (sheet, _), (m, label, unit) in METRICS.items()],
        )
        db.execute(
            "CREATE TABLE figures (metric TEXT, country TEXT, year INTEGER, value REAL,"
            " estimate INTEGER, PRIMARY KEY (metric, country, year))"
        )
        db.executemany("INSERT INTO figures VALUES (?, ?, ?, ?, ?)", rows)
    db.close()


def prepare() -> None:
    listed = manifest()
    items = passages(listed)
    for d in listed["documents"]:
        if d.get("sha256") not in (None, fingerprint(items, d["id"])):
            print(f"  note: nato.int has changed the text of {d['title']} since the evaluation")
    with (config.DATA / "passages.jsonl").open("w", encoding="utf-8") as file:
        for p in items:
            file.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    rows = read_figures(config.DATA / "raw" / f"{listed['figures']['id']}.xlsx")
    write_figures(rows, config.DATA / "figures.sqlite")
    print(f"  {len(items)} passages, {len(rows)} figures")


def load_passages() -> list[Passage]:
    lines = (config.DATA / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    return [Passage(**json.loads(line)) for line in lines]
