"""Write the tables of the README from evals/results. --check fails if they are out of date.

uv run python evals/readme_tables.py [--check]
"""

import json
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

from defence_research import trace

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
KINDS = {
    "document": "one document",
    "figures": "the tables",
    "two_source": "**two sources**",
    "half": "half of it has no answer",
    "unanswerable": "no answer in the sources",
    "all": "all",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def share(n: int, of: int) -> str:
    return f"{n} of {of}"


def evidence() -> str:
    agent, plain = load("agent"), load("baseline")
    rows = []
    for kind in ("document", "figures", "two_source", "half", "all"):
        a, b = agent["summary"][kind], plain["summary"][kind]
        n = a["evidence_questions"]
        rows.append(
            [
                KINDS[kind],
                share(a["evidence_complete"], n),
                share(b["evidence_complete"], n),
                share(a["right_tools"], n),
            ]
        )
    head = ["Question needs", "All evidence found: agent", "plain RAG", "Agent: right tools"]
    a, b = agent["summary"]["unanswerable"], plain["rows"]
    nothing = [r["status"] == "not_found" for r in b if r["id"].startswith("u")]
    a_all = {r["id"]: all(r["evidence"]) for r in agent["rows"] if r["evidence"]}
    b_all = {r["id"]: all(r["evidence"]) for r in b if r["evidence"]}
    only_a = sum(a_all[i] and not b_all[i] for i in a_all)
    only_b = sum(b_all[i] and not a_all[i] for i in a_all)
    return (
        table(head, rows)
        + f"\n\nOf the {a['questions']} questions without an answer in the sources, the agent "
        f"returned nothing for {a['correct_per_run'][0]} and plain RAG for {sum(nothing)}.\n"
        f"Only the agent had all the evidence in {only_a} questions, only plain RAG in {only_b} "
        f"({paired(only_a, only_b)})."
    )


def paired(a: int, b: int) -> str:
    """Exact sign test on the questions where the two systems differ."""
    n = a + b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2**n)
    shown = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
    return f"exact paired test: {shown}, " + (
        "more than chance" if p < 0.05 else "so chance is not ruled out"
    )


def always_right(result: dict) -> set[str]:
    right = Counter(r["id"] for r in result["rows"] if r["correct"])
    return {i for i, n in right.items() if n == result["runs"]}


def answers() -> str:
    systems = [
        ("Agent, quotes, no model", load("agent")),
        (f"Agent, `{load('agent-model')['model']}` writes", load("agent-model")),
        (f"Plain RAG, `{load('baseline-model')['model']}` writes", load("baseline-model")),
    ]
    rows = []
    for name, result in systems:
        s, two = result["summary"]["all"], result["summary"]["two_source"]
        rows.append(
            [
                name,
                " / ".join(map(str, s["correct_per_run"])),
                s["correct_in_all_runs"] if result["runs"] > 1 else "same every time",
                share(two["correct_in_all_runs"], two["questions"]),
                share(s["answers_with_uncovered_numbers"], s["answers"]),
            ]
        )
    n = systems[0][1]["summary"]["all"]["questions"]
    head = [
        f"Correct answers, {n} questions",
        "Each run",
        "In all three runs",
        "Two sources, in all runs",
        "Answers with a number that is in no source",
    ]
    mine, plain = always_right(load("agent-model")), always_right(load("baseline-model"))
    test = paired(len(mine - plain), len(plain - mine))
    asked = load("agent-model")["rows"]
    refused = sum(bool(r["refused"]) for r in asked)
    shown = [r for r in asked if r["written_by"] == "model"]
    wrong = sum(not r["correct"] for r in shown)
    return (
        table(head, rows)
        + f"\n\nRight in all three runs, both with the model: agent {len(mine)}, plain RAG "
        f"{len(plain)} ({test}).\n\n"
        f"In {len(asked)} runs of the agent the model wrote {refused + len(shown)} texts. The "
        f"check refused {refused} of them, and the agent quoted its evidence instead. Of the "
        f"{len(shown)} texts that passed, none has a number without a source, but {wrong} miss a "
        "key fact or are wrong in another way."
    )


def cost() -> str:
    rows = []
    for name, file in (
        ("Agent, quotes, no model", "agent"),
        ("Agent, model writes", "agent-model"),
        ("Plain RAG, model writes", "baseline-model"),
    ):
        s, seconds = load(file)["summary"]["all"], load("latency")[file]
        rows.append(
            [
                name,
                f"{s['tool_calls']:.1f}",
                f"{s['model_calls']:.1f}",
                f"{s['tokens']:,}",
                f"{seconds['median']} s",
                f"{seconds['median_two_sources']} s",
                f"{seconds['max']} s",
            ]
        )
    head = [
        "Per question",
        "Tool calls",
        "Model calls",
        "Tokens",
        "Median time",
        "Median, two sources",
        "Slowest",
    ]
    return table(head, rows)


def controls() -> str:
    names = [
        "agent",
        "control-search",
        "control-router",
        "dense",
        "words",
        "no-filter",
        "one-search",
        "agent-model-plans",
    ]
    rows = []
    for name in names:
        result = load(name)
        s = result["summary"]["all"]
        label = "**the agent**" if name == "agent" else result["label"]
        rows.append(
            [
                label.replace("model", f"`{result['model']}`") if result["model"] else label,
                share(s["evidence_complete"], s["evidence_questions"]),
                share(s["right_tools"], s["evidence_questions"]),
                share(s["correct_per_run"][0], s["questions"]),
            ]
        )
    return table(["Change", "All evidence found", "Right tools", "Correct"], rows)


def first_set() -> str:
    before, after = load("first-run/agent"), load("repaired/agent")
    plain = load("first-run/baseline")["summary"]
    rows = [
        [
            label,
            share(r["summary"]["all"]["correct_per_run"][0], r["summary"]["all"]["questions"]),
            share(r["summary"]["all"]["evidence_complete"], plain["all"]["evidence_questions"]),
            share(
                r["summary"]["two_source"]["evidence_complete"], plain["two_source"]["questions"]
            ),
        ]
        for label, r in (
            ("First set, first run", before),
            ("First set, after the repairs", after),
            ("**New set, one run**", load("agent")),
        )
    ]
    new = load("agent")["summary"]
    rows[2][2] = share(new["all"]["evidence_complete"], new["all"]["evidence_questions"])
    rows[2][3] = share(new["two_source"]["evidence_complete"], new["two_source"]["questions"])
    return table(["Agent, quotes", "Correct", "All evidence found", "Two sources"], rows)


def source() -> str:
    s = load("source_check")
    same = s["database_before"] == s["database_after"]
    return (
        f"In {s['questions']} questions the answers showed {s['figures_checked']} figures from the "
        f"tables. {len(s['different_from_spreadsheet'])} of them differ from the spreadsheet, "
        f"which a separate script reads again. The database had {s['database_before']['rows']:,} "
        f"rows before and {s['database_after']['rows']:,} after, and its checksum "
        f"{'did not change' if same else 'CHANGED'}."
    )


def example() -> str:
    saved = load("example_trace")
    return f"```mermaid\n{trace.mermaid(saved['question'], saved['trace'])}\n```"


BLOCKS = {f.__name__: f for f in (evidence, answers, cost, controls, first_set, source, example)}


def main() -> None:
    path = ROOT / "README.md"
    text = old = path.read_text(encoding="utf-8")
    for name, block in BLOCKS.items():
        pattern = rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)"
        if not re.search(pattern, text, re.S):
            raise SystemExit(f"README.md has no block {name}")
        content = block()
        text = re.sub(pattern, lambda m, c=content: f"{m[1]}{c}\n{m[2]}", text, flags=re.S)
    if "--check" in sys.argv:
        if text != old:
            raise SystemExit("README.md is out of date: run evals/readme_tables.py")
        print("README.md matches evals/results")
        return
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
