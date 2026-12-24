"""Run one configuration over the gold questions and save the scores.

uv run python evals/run.py agent            quotes, no language model
uv run python evals/run.py agent-model      three runs with the language model of LLM_MODEL
uv run python evals/run.py baseline-model   the same for plain retrieval-augmented generation
uv run python evals/run.py --list
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

from defence_research import baseline, checks, config, llm, planner, store
from defence_research.agent import Agent, Limits

HERE = Path(__file__).parent
RESULTS = HERE / "results"
NOTHING = re.compile(
    r"not found|\b(?:is|are|was|were|does|do|did) not (?:\w+ )?(?:provide|mention|specif|contain|"
    r"includ|stat|give|avail|address|say)|no information|cannot be (?:found|answered)",
    re.I,
)


def gold() -> list[dict]:
    return yaml.safe_load((HERE / "gold.yaml").read_text(encoding="utf-8"))


# --- scoring -------------------------------------------------------------------------------------


def found_evidence(wanted: list[str], passages: set[str], cells: set[tuple]) -> list[bool]:
    """Which lines of the gold evidence did the system see?"""

    def seen(item: str) -> bool:
        if item in passages:
            return True
        parts = item.split("/")
        if len(parts) != 3:
            return False
        metric, country, year = parts
        if country == "*":  # all Allies of one year
            in_cells = len({c for m, c, y in cells if (m, y) == (metric, int(year))}) > 20
            return in_cells or f"{metric}/{year}" in passages
        in_text = {f"{metric}/{country}", f"{metric}/{year}"} & passages
        return (metric, country, int(year)) in cells or bool(in_text)

    return [any(seen(alternative) for alternative in line.split("|")) for line in wanted]


def is_correct(question: dict, answer: str, status: str) -> bool:
    text = re.sub(r"\[\d+\]", "", answer.split("\nSource:")[0])
    says_nothing_found = status == "not_found" or bool(NOTHING.search(text))
    if question["type"] == "unanswerable":
        return says_nothing_found
    facts = all(re.search(f, text, re.I) for f in question["facts"])
    if question["type"] == "half":
        return facts and (status == "partial" or says_nothing_found)
    return facts and status == "answered"


# --- systems -------------------------------------------------------------------------------------


def ask_agent(question: dict, agent: Agent, seed: int) -> dict:
    agent.seed = seed
    r = agent.ask(question["question"])
    found = [e for e in r.evidence if e.found]
    passages = {h.passage.id for e in found for h in e.hits}
    cells = {row[:3] for e in found for row in e.rows}
    return {
        "status": r.status,
        "correct": is_correct(question, r.answer, r.status),
        "evidence": found_evidence(question.get("evidence", []), passages, cells),
        "tools": [s.tool for s in r.steps],
        "tool_calls": r.meter.tool_calls,
        "searches_again": sum(e["node"] == "rewrite" for e in r.trace),
        "model_calls": r.meter.model_calls,
        "tokens": r.meter.tokens,
        "usd": r.meter.usd,
        "seconds": round(r.seconds, 2),
        "written_by": r.written_by,
        "plan_by": r.trace[0]["by"].split(",")[0],
        "refused": next((e["problems"] for e in r.trace if e["node"] == "check"), []),
        "uncovered_numbers": uncovered(r.answer, " ".join(e.text for e in found), question),
    }


def ask_baseline(question: dict, complete, seed: int) -> dict:
    r = baseline.ask(question["question"], seed, complete)
    passages = {h.passage.id for h in r.hits} if r.status == "answered" else set()
    source = " ".join(f"{h.passage.title} {h.passage.ref} {h.passage.text}" for h in r.hits)
    return {
        "status": r.status,
        "correct": bool(complete) and is_correct(question, r.answer, r.status),
        "evidence": found_evidence(question.get("evidence", []), passages, set()),
        "tool_calls": 1,
        "model_calls": int(bool(complete) and r.status == "answered"),
        "tokens": r.tokens,
        "usd": r.usd,
        "seconds": round(r.seconds, 2),
        "uncovered_numbers": uncovered(r.answer, source, question),
    }


def uncovered(answer: str, source: str, question: dict) -> list[float]:
    """Numbers in the answer that are neither in a source nor in the question."""
    text = answer.split("\nSource:")[0]
    if "\nNot found:" in text or text.startswith(("Not found", "Stopped")):
        text = re.sub(r"(?m)^(Not found|Stopped).*$", "", text)
    known = checks.numbers(source) | checks.numbers(question["question"])
    known |= {v for w, v in checks.WORDS.items() if re.search(rf"\b{w}\b", source)}
    references = checks.numbers(" ".join(re.findall(r"paragraph \d+|Article \d+", text)))
    return sorted(checks.numbers(text) - known - references)


def other_questions_passages(query, document=None, k=5):
    """Control: every search returns the passages of a different question."""
    texts = [q["question"] for q in gold()]
    number = sum(map(ord, query)) % len(texts)
    return store.store().search(texts[number], None, k)


def inverted_router() -> None:
    """Control: documents questions go to the tables and the other way round."""
    router = planner.router()
    score = router.score
    router.score = lambda text: -score(text)


def searching(mode: str):
    return lambda query, document=None, k=5: store.store().search(query, document, k, mode)


def no_filter(query, document=None, k=5):
    return store.store().search(query, None, k)


SYSTEMS = {
    # name: (what it is, runs, function that makes the system)
    "agent": ("agent, quotes instead of a model", 1, lambda: Agent(use_model=False)),
    "agent-model": ("agent, model writes", 3, Agent),
    "agent-model-plans": ("agent, model plans and writes", 1, lambda: Agent(planner="model")),
    "baseline": ("plain RAG, search only", 1, lambda: None),
    "baseline-model": ("plain RAG, model writes", 3, lambda: llm.complete),
    "control-search": (
        "control: passages of another question",
        1,
        lambda: Agent(use_model=False, search=other_questions_passages),
    ),
    "control-router": (
        "control: router inverted",
        1,
        lambda: (inverted_router(), Agent(use_model=False))[1],
    ),
    "dense": ("meaning only", 1, lambda: Agent(use_model=False, search=searching("dense"))),
    "words": ("words only", 1, lambda: Agent(use_model=False, search=searching("words"))),
    "no-filter": (
        "without the document filter",
        1,
        lambda: Agent(use_model=False, search=no_filter),
    ),
    "one-search": (
        "without a second search",
        1,
        lambda: Agent(use_model=False, limits=Limits(attempts=1)),
    ),
}


# --- summary -------------------------------------------------------------------------------------


def summarise(questions: list[dict], rows: list[dict], runs: int) -> dict:
    kinds = {q["id"]: q["type"] for q in questions}
    wanted = {q["id"]: q.get("tools") for q in questions}
    summary = {}
    for kind in [*dict.fromkeys(kinds.values()), "all"]:
        ids = [i for i, k in kinds.items() if kind in (k, "all")]
        mine = [r for r in rows if r["id"] in ids]
        correct = Counter(r["id"] for r in mine if r["correct"])
        with_evidence = [r for r in mine if r["run"] == 1 and r["evidence"]]
        summary[kind] = {
            "questions": len(ids),
            "correct_per_run": [
                sum(r["correct"] for r in mine if r["run"] == n) for n in range(1, runs + 1)
            ],
            "correct_in_all_runs": sum(correct[i] == runs for i in ids),
            "evidence_complete": sum(all(r["evidence"]) for r in with_evidence),
            "evidence_questions": len(with_evidence),
            "evidence_lines_found": sum(sum(r["evidence"]) for r in with_evidence),
            "evidence_lines": sum(len(r["evidence"]) for r in with_evidence),
            "right_tools": sum(r["run"] == 1 and r.get("tools") == wanted[r["id"]] for r in mine),
            "tool_calls": round(statistics.mean(r["tool_calls"] for r in mine), 2),
            "searches_again": sum(r.get("searches_again", 0) for r in mine if r["run"] == 1),
            "model_calls": round(statistics.mean(r["model_calls"] for r in mine), 2),
            "tokens": round(statistics.mean(r["tokens"] for r in mine)),
            "usd": round(sum(r["usd"] for r in mine), 4),
            "seconds_median": round(statistics.median(r["seconds"] for r in mine), 2),
            "seconds_max": max(r["seconds"] for r in mine),
            "written_by_model": sum(r.get("written_by") == "model" for r in mine),
            "answers_with_uncovered_numbers": sum(bool(r["uncovered_numbers"]) for r in mine),
            "answers": len(mine),
        }
    return summary


def run(name: str, questions: list[dict], runs: int | None = None) -> dict:
    label, default_runs, make = SYSTEMS[name]
    planner.router.cache_clear()  # a control may have changed it
    system, runs = make(), runs or default_runs
    ask = ask_baseline if name.startswith("baseline") else ask_agent
    ask(questions[0], system, 0)  # load the models before the clock starts
    rows = []
    for n in range(1, runs + 1):
        for question in questions:
            rows.append({"id": question["id"], "run": n} | ask(question, system, n))
            print(".", end="", file=sys.stderr, flush=True)
    model = config.LLM_MODEL if any(r["model_calls"] for r in rows) else None
    return {
        "name": name,
        "label": label,
        "date": date.today().isoformat(),
        "model": model,
        "runs": runs,
        "summary": summarise(questions, rows, runs),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list or not args.names:
        print("\n".join(f"{name:20}{label}" for name, (label, *_) in SYSTEMS.items()))
        return
    for name in args.names:
        start = time.time()
        result = run(name, gold())
        RESULTS.mkdir(exist_ok=True)
        suffix = "" if config.LLM_PROVIDER == "ollama" or not result["model"] else "-hosted"
        text = json.dumps(result, indent=1, ensure_ascii=False)
        text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", text)
        (RESULTS / f"{name}{suffix}.json").write_text(text + "\n", encoding="utf-8")
        s = result["summary"]["all"]
        print(
            f"\n{name}: correct {s['correct_per_run']} of {s['questions']}, evidence complete "
            f"{s['evidence_complete']} of {s['evidence_questions']}, {time.time() - start:.0f} s"
        )


if __name__ == "__main__":
    main()
