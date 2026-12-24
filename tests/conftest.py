"""The tests run on a small invented corpus. NATO's texts are not part of the repository."""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

FIXTURE = Path(__file__).parent / "fixture"
DATA = Path(tempfile.mkdtemp())
os.environ["DRA_DATA"] = str(DATA)  # before defence_research is imported

from defence_research import llm, sources, store  # noqa: E402


def pytest_sessionstart() -> None:
    text = (FIXTURE / "sources.yaml").read_text(encoding="utf-8")
    (DATA / "sources.yaml").write_text(text, encoding="utf-8")
    listed = yaml.safe_load(text)
    titles = {d["id"]: d for d in sources.manifest()["documents"]}
    with (DATA / "passages.jsonl").open("w", encoding="utf-8") as file:
        for document, texts in listed["passages"].items():
            d = titles[document]
            for i, passage in enumerate(texts, 1):
                p = sources.Passage(
                    f"{document}/{i}",
                    document,
                    d["title"],
                    d["date"],
                    f"paragraph {i}",
                    passage,
                    d["url"],
                )
                file.write(json.dumps(asdict(p)) + "\n")
    rows = [
        (metric, country, year, value, False)
        for metric, country, years in listed["figures_rows"]
        for year, value in years.items()
    ]
    sources.write_figures(rows, DATA / "figures.sqlite")
    store.build()


@pytest.fixture
def scripted():
    """A language model that says what the test tells it to say, and notes what it was asked."""

    class Model:
        def __init__(self) -> None:
            self.replies, self.asked = [], []

        def __call__(self, system, message, schema=None, seed=0):
            self.asked.append(message)
            reply = self.replies.pop(0) if self.replies else ""
            text = reply(message) if callable(reply) else reply
            return llm.Completion(text, 100, 10)

    return Model()
