"""Time per question. The three systems take turns, so the load of the machine is the same.

uv run python evals/latency.py
"""

import json
import statistics
from pathlib import Path

import run

from defence_research import baseline, llm
from defence_research.agent import Agent

QUOTES, WRITES = Agent(use_model=False), Agent()
SYSTEMS = {
    "agent": lambda q: QUOTES.ask(q).seconds,
    "agent-model": lambda q: WRITES.ask(q).seconds,
    "baseline-model": lambda q: baseline.ask(q, 0, llm.complete).seconds,
}


def main() -> None:
    questions = run.gold()
    for ask in SYSTEMS.values():
        ask(questions[0]["question"])  # load the models before the clock starts
    seconds = {name: {} for name in SYSTEMS}
    for number, question in enumerate(questions):
        names = list(SYSTEMS)
        for name in names[number % 3 :] + names[: number % 3]:
            seconds[name][question["id"]] = SYSTEMS[name](question["question"])
    two = [q["id"] for q in questions if q["type"] == "two_source"]
    result = {
        name: {
            "median": round(statistics.median(times.values()), 1),
            "median_two_sources": round(statistics.median(times[i] for i in two), 1),
            "max": round(max(times.values()), 1),
        }
        for name, times in seconds.items()
    }
    path = Path(__file__).parent / "results" / "latency.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
