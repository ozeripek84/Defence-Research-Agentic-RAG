"""The comparison: plain retrieval-augmented generation. One search, one model call, no steps.

Same embedding model, same grader, same threshold and same language model as the agent. The
expenditure tables are written out as passages, so that this system can find the figures as well.
"""

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from defence_research import agent, checks, config, figures, llm, planner, sources, store
from defence_research.sources import Passage
from defence_research.store import Hit

TOP_K = 8


def table_passages() -> list[Passage]:
    """One passage per metric and country, and one per metric and year."""
    db = figures.connection()
    metrics = {
        m: (label, unit) for m, label, unit in db.execute("SELECT metric, label, unit FROM metrics")
    }
    lines = defaultdict(list)
    for metric, country, year, value in db.execute(
        "SELECT metric, country, year, value FROM figures ORDER BY metric, year, country"
    ):
        shown = f"{value:.2f}%" if metrics[metric][1] == "%" else f"{value:,.10g}"
        lines[metric, country].append(f"{year}: {shown}")
        lines[metric, str(year)].append(f"{country}: {shown}")
    listed = sources.manifest()["figures"]
    result = []
    for (metric, of), values in lines.items():
        label, unit = metrics[metric]
        text = f"{label}, {of}" + (f" ({unit})" if unit != "%" else "") + ". " + "; ".join(values)
        ref = f"{label}, {of}"
        result.append(
            Passage(f"{metric}/{of}", "figures", listed["title"], "2026", ref, text, listed["url"])
        )
    return result


def build() -> None:
    items = sources.load_passages() + table_passages()
    store.Store(items, config.DATA / "index_baseline").client.close()


@lru_cache(maxsize=1)
def _store() -> store.Store:
    return store.open_store(config.DATA / "index_baseline")


@dataclass
class Report:
    question: str
    answer: str
    status: str
    hits: list[Hit]
    tokens: int
    usd: float
    seconds: float


def ask(question: str, seed: int = 0, complete: Callable | None = llm.complete) -> Report:
    """complete=None: search only."""
    start = time.perf_counter()
    topic = " ".join(planner.topic(question))
    hits = store.grade(question, topic, _store().search(question, k=20))[:TOP_K]
    answer, status, tokens, usd = "Not found.", "not_found", 0, 0.0
    if checks.relevant(hits):
        status = "answered"
        if complete:
            passages = [h.passage for h in hits]
            listed = "\n\n".join(
                f"[{i}] {p.title}, {p.ref}: {p.text}" for i, p in enumerate(passages, 1)
            )
            c = complete(agent.WRITE, agent.task(listed, question), None, seed)
            answer = c.text.strip().removeprefix("Answer:").strip()
            tokens, usd = c.input_tokens + c.output_tokens, c.cost_usd
    return Report(question, answer, status, hits, tokens, usd, time.perf_counter() - start)
