"""Web search: the interface only. No provider is connected, and the agent runs without one.

A provider is a function `query -> list[Passage]`, given to Agent(web=...). It is asked only when
the documents have no answer after the last attempt. Its pages go through the same grader, the same
filter and the same number check as NATO's own texts.
"""

import json
from collections.abc import Callable
from pathlib import Path

from defence_research.sources import Passage


def recorded(path: Path) -> Callable[[str], list[Passage]]:
    """Replays saved results, {query: [{title, url, date, text}, ...]}. Used in the tests."""
    saved = json.loads(path.read_text(encoding="utf-8"))

    def search(query: str) -> list[Passage]:
        return [
            Passage(p["url"], "web", p["title"], p["date"], "web page", p["text"], p["url"])
            for p in saved.get(query, [])
        ]

    return search
