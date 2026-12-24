"""Every figure in an answer against NATO's spreadsheet, and the database before and after.

The spreadsheet is read here a second time, without the code of the figures tool.

uv run python evals/source_check.py
"""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import openpyxl
import yaml

from defence_research import config
from defence_research.agent import Agent

HERE = Path(__file__).parent
# sheet and number of the year table on it -> the words that the answer uses
TABLES = {
    ("Table 1", 0): "defence expenditure, national currency",
    ("Table 2", 0): "defence expenditure, current prices",
    ("Table 3", 0): "defence expenditure as a share of GDP",
    ("Table 3", 1): "annual real change of defence expenditure",
    ("Table 6", 0): "GDP per capita, 2021 prices",
    ("Table 6", 1): "defence expenditure per capita",
    ("Table 7", 0): "military personnel",
    ("Table 8a", 0): "equipment share of defence expenditure",
    ("Table 8a", 1): "personnel share of defence expenditure",
    ("Table 8b", 0): "infrastructure share of defence expenditure",
}
VALUE = re.compile(r"([A-Z][\w ]+?), (20\d\d)(?: \(estimate\))?: (-?[\d,]+(?:\.\d+)?)")
IN_LIST = re.compile(r"([A-Z][\w ]+?) \((-?[\d,]+(?:\.\d+)?)")


def spreadsheet() -> dict[tuple[str, str, int], float]:
    book = openpyxl.load_workbook(config.DATA / "raw" / "figures-2026.xlsx", data_only=True)
    cells = {}
    for (sheet, wanted), label in TABLES.items():
        table, years = -1, []
        for first, *values in book[sheet].iter_rows(values_only=True):
            if first is None and 2014 in values:
                table, years = table + 1, [int(str(v)[:4]) if v else 0 for v in values]
            elif first and table == wanted:
                country = str(first).split("(")[0].rstrip("* ")
                cells |= {(label, country, y): v for y, v in zip(years, values, strict=True)}
    return cells


def state(file: Path) -> dict:
    rows = sqlite3.connect(file).execute("SELECT COUNT(*) FROM figures").fetchone()[0]
    return {"rows": rows, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()[:16]}


def main() -> None:
    cells, agent = spreadsheet(), Agent(use_model=False)
    database = config.DATA / "figures.sqlite"
    before, checked, wrong, questions = state(database), 0, [], 0
    for name in ("gold.yaml", "first.yaml"):
        for question in yaml.safe_load((HERE / name).read_text(encoding="utf-8")):
            questions += 1
            for line in agent.ask(question["question"]).answer.splitlines():
                label = next((t for t in TABLES.values() if line.startswith(f"{t}:")), None)
                if label is None:
                    continue
                text = line.removeprefix(f"{label}: ")
                shown = [(c, int(y), v) for c, y, v in VALUE.findall(text)]
                if year := re.search(r" in (20\d\d)", text):
                    shown += [(c, int(year[1]), v) for c, v in IN_LIST.findall(text)]
                for country, y, value in shown:
                    checked += 1
                    source = cells.get((label, country.strip(), y))
                    if source is None or abs(source - float(value.replace(",", ""))) > 0.005:
                        wrong.append([question["id"], label, country, y, value, source])
    result = {
        "questions": questions,
        "figures_checked": checked,
        "different_from_spreadsheet": wrong,
        "database_before": before,
        "database_after": state(database),
    }
    text = json.dumps(result, indent=1, ensure_ascii=False)
    (HERE / "results" / "source_check.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
