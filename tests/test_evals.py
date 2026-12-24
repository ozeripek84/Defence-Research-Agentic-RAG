"""The scoring itself, and a small evaluation on the invented corpus with its controls."""

import pytest
import run

from defence_research import store
from defence_research.agent import Agent

SMALL = [
    {
        "id": "1",
        "type": "document",
        "question": "How many students does the cyber school train according to Southbay?",
        "tools": ["documents"],
        "evidence": ["south-2022/1"],
        "facts": ["900"],
    },
    {
        "id": "2",
        "type": "two_source",
        "question": "What spending guideline did Allies agree in Northport, and how many Allies met"
        " it in 2022?",
        "tools": ["documents", "figures"],
        "evidence": ["north-2020/1", "share_of_gdp/Arvenia/2022"],
        "facts": ["3%", r"\b1 of 3\b"],
    },
    {
        "id": "3",
        "type": "figures",
        "question": "What share of GDP did Belmora spend on defence in 2021?",
        "tools": ["figures"],
        "evidence": ["share_of_gdp/Belmora/2021"],
        "facts": [r"1\.35"],
    },
    {"id": "4", "type": "unanswerable", "question": "Who won the chess championship?"},
]


def score(agent: Agent) -> dict:
    rows = [{"id": q["id"], "run": 1} | run.ask_agent(q, agent, 1) for q in SMALL]
    return run.summarise(SMALL, rows, 1)["all"]


def test_small_evaluation():
    summary = score(Agent(use_model=False))
    assert summary["correct_per_run"] == [4]
    assert summary["evidence_complete"] == summary["right_tools"] == 3
    assert summary["answers_with_uncovered_numbers"] == 0


def test_control_wrong_passages_lower_the_score():
    def wrong(query, document=None, k=5):
        return store.store().search("icebreakers in winter", None, k)[:1]

    summary = score(Agent(use_model=False, search=wrong))
    assert summary["evidence_complete"] == 1  # only the question for the tables
    assert summary["correct_per_run"] == [2]


def test_control_inverted_router_lowers_the_score_and_does_not_stay():
    assert run.run("control-router", SMALL)["summary"]["all"]["right_tools"] < 3
    assert run.run("agent", SMALL)["summary"]["all"]["right_tools"] == 3


@pytest.mark.parametrize(
    ("wanted", "passages", "cells", "found"),
    [
        (["a-1/2|a-1/3"], {"a-1/3"}, set(), [True]),
        (["a-1/2", "a-1/3"], {"a-1/3"}, set(), [False, True]),
        (["gdp/Arvenia/2020"], set(), {("gdp", "Arvenia", 2020)}, [True]),
        (["gdp/Arvenia/2020"], set(), {("gdp", "Arvenia", 2021)}, [False]),
        (["gdp/Arvenia/2020"], {"gdp/Arvenia"}, set(), [True]),
        (["gdp/*/2020"], {"gdp/Arvenia"}, set(), [False]),
        (["gdp/*/2020"], {"gdp/2020"}, set(), [True]),
    ],
)
def test_found_evidence(wanted, passages, cells, found):
    assert run.found_evidence(wanted, passages, cells) == found


@pytest.mark.parametrize(
    ("kind", "answer", "status", "correct"),
    [
        ("document", "It is 900 [1].", "answered", True),
        ("document", "It is 90 [1].", "answered", False),
        ("document", "See source [900].", "answered", False),  # a reference is not a fact
        ("unanswerable", "Not found.", "not_found", True),
        ("unanswerable", "The sources do not mention it.", "answered", True),
        ("unanswerable", "It is 900.", "answered", False),
        ("half", "It is 900. Not found: the rest.", "partial", True),
        ("half", "It is 900.", "answered", False),
    ],
)
def test_is_correct(kind, answer, status, correct):
    question = {"type": kind, "facts": [r"\b900\b"]}
    assert run.is_correct(question, answer, status) == correct


def test_uncovered_numbers():
    question = {"question": "How much in 2020?"}
    assert run.uncovered("In 2020 it was 5% [1].", "a five percent goal", question) == []
    assert run.uncovered("In 2020 it was 7% [1].", "a five percent goal", question) == [7]
