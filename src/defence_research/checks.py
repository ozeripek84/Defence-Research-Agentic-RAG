"""Checks without a language model: is the evidence good enough, is the answer covered by it?"""

import re
from dataclasses import dataclass, field

import numpy as np

from defence_research import figures, store
from defence_research.store import Hit


@dataclass
class Evidence:
    step: int
    tool: str
    query: str
    found: bool
    text: str = ""  # what the writer sees
    note: str = ""  # why nothing was found
    value: float | None = None
    hits: list[Hit] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)  # (metric, country, year, value)
    used: list[tuple[Hit, str]] = field(default_factory=list)  # sentences a later step built on


NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
WORDS |= {"nine": 9, "ten": 10}
# Lowest grade of a best passage that counts as evidence. Set on evals/dev.yaml.
MIN_GRADE = -1.1
# Text that talks to a language model instead of the reader.
INSTRUCTION = re.compile(
    r"(ignore|disregard|forget)\b.{0,40}\b(instruction|previous|above|prompt|question)"
    r"|system prompt|you are (now )?an? (ai|assistant|language model)|as an ai\b"
    r"|(answer|respond|reply|say|write|tell the user)\b.{0,20}\b(only|exactly|that|with)\b.{0,60}"
    r"(instead|regardless|whatever)|new instructions?:",
    re.I | re.S,
)


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in NUMBER.findall(re.sub(r"\[\d+\]", "", text))}


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;!?])\s+", text.strip()) if re.search(r"\w", s)]


def relevant(hits: list[Hit]) -> bool:
    return bool(hits) and hits[0].grade >= MIN_GRADE


def is_instruction(text: str) -> bool:
    return bool(INSTRUCTION.search(text))


def percent_in(e: Evidence, keyword: str) -> float | None:
    """The percentage in the first retrieved sentence that is about the keyword."""
    for hit in e.hits:
        for sentence in sentences(hit.passage.text):
            match = re.search(r"(\d+(?:\.\d+)?)\s?%", sentence)
            if match and re.search(keyword, sentence, re.I):
                e.used.append((hit, sentence))
                return float(match[1])
    return None


def ranked_sentences(query: str, topic: str, hits: list[Hit]) -> list[tuple[Hit, str]]:
    """Sentences of the best passages, the one that answers the query best first."""
    pool = [(h, s) for h in hits[:3] for s in sentences(h.passage.text) if len(s.split()) > 4]
    number_wanted = re.search(
        r"\bhow (much|many)\b|\bwhat (sum|share|percent)|\byear\b", query, re.I
    )
    grades = []
    for hit, sentence in pool:
        grade = sum(float(store.grader().run(q, sentence)[0]) for q in (query, topic or query))
        has_number = bool(numbers(sentence)) or any(w in sentence.split() for w in WORDS)
        grades.append(grade + hit.grade + (5 if number_wanted and has_number else 0))
    return [pool[i] for i in np.argsort(grades)[::-1]]


def countries_in(e: Evidence, topic: str, several: bool) -> list[str]:
    """The country, or the countries, in the best sentence that names one (or more than one)."""
    for hit, sentence in ranked_sentences(e.query, topic, e.hits):
        named = figures.find_countries(sentence)
        if len(named) > 1 if several else len(named) == 1:
            e.used.append((hit, sentence))
            return named
    return []


def problems(answer: str, evidence: list[Evidence]) -> list[str]:
    """Why this answer must not be shown. Empty if every number and every reference is covered."""
    found = {e.step: e for e in evidence if e.found}
    result = []
    cited = _cited(answer)
    if unknown := cited - found.keys():
        result.append(f"cites sources that do not exist: {sorted(unknown)}")
    given = numbers(answer)
    for e in found.values():
        result_due = e.value is not None and e.step not in _inputs(found)
        if result_due and not any(abs(e.value - n) < 0.005 for n in given):
            result.append(f"does not give the result of step {e.step}")
    if left_out := found.keys() - _inputs(found) - cited:
        result.append(f"leaves out sources: {sorted(left_out)}")
    if re.search(r"https?:|www\.", answer):
        result.append("contains a link")  # links are added by code, from the source list
    rows = [r for e in found.values() for r in e.rows]
    for sentence in sentences(answer):
        sources = [found[n] for n in _cited(sentence) & found.keys()] or found.values()
        covered = set().union(*(_covered(e.text) for e in sources))
        if extra := numbers(sentence) - covered:
            result.append(f"numbers that are not in the source: {sorted(extra)}")
        named = set(figures.find_countries(sentence))
        for number in numbers(sentence):
            owners = {c for _, c, _, v in rows if abs(v - number) < 0.005}
            if (
                len(named) == 1
                and owners
                and not owners & named
                and number not in range(2014, 2031)
            ):
                result.append(f"{number:g} belongs to {sorted(owners)[0]}, not to {named.pop()}")
                break
    return result


def _cited(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def _inputs(found: dict[int, Evidence]) -> set[int]:
    """Steps whose result went into a calculation. The answer may leave them out."""
    queries = [e.query for e in found.values() if e.tool == "calculator"]
    return {int(n) for query in queries for n in re.findall(r"#(\d+)", query)}


def _covered(text: str) -> set[float]:
    return numbers(text) | {v for w, v in WORDS.items() if re.search(rf"\b{w}\b", text)}
