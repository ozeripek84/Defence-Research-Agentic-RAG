"""Turns a question into steps. Two planners with the same output:

rules  splits the question at "and how many ...", sends each part to a tool with a small classifier
       and links the parts ("that guideline" -> the result of the step before). No language model.
model  asks the language model for the same steps as JSON.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import yaml

from defence_research import config, figures, sources, store

TOOLS = ("documents", "figures", "calculator")
MAX_STEPS = 6


@dataclass
class Step:
    tool: str
    query: str
    documents: tuple[str, ...] = ()  # search only these
    carried: bool = False  # the documents were named in an earlier part of the question


class PlanError(Exception):
    pass


# --- router --------------------------------------------------------------------------------------


class Router:
    """Ridge regression on question embeddings: above 0 is figures, below 0 is documents."""

    def __init__(self) -> None:
        text = (config.ROOT / "data" / "router_examples.yaml").read_text(encoding="utf-8")
        examples = yaml.safe_load(text)
        lines = [(line, 1.0) for line in examples["figures"]]
        lines += [(line, -1.0) for line in examples["documents"]]
        x = np.array([store.embedder().encode(line) for line, _ in lines])
        y = np.array([label for _, label in lines])
        self.mean, self.bias = x.mean(0), y.mean()
        x = x - self.mean
        self.weights = np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ (y - self.bias))

    def score(self, text: str) -> float:
        return float((store.embedder().encode(text) - self.mean) @ self.weights + self.bias)

    def route(self, text: str) -> str:
        return "figures" if self.score(text) > 0 else "documents"


@lru_cache(maxsize=1)
def router() -> Router:
    return Router()


@lru_cache(maxsize=1)
def _names() -> list[tuple[str, str, str]]:
    return [(d["id"], d["title"], d["names"]) for d in sources.manifest()["documents"]]


def named_documents(text: str) -> tuple[str, ...]:
    return tuple(i for i, _, names in _names() if re.search(rf"\b(?:{names})\b", text, re.I))


# --- planner without a model ----------------------------------------------------------------------

QUESTION_WORD = r"(?:how|what|which|who|when|where|did|does|do|was|were|is|are|has|have|by how)"
CHANGE = (
    r"by how (?:much|many)|difference|how much (?:more|less|higher|lower|larger)|percentage points"
)
POINTS_BACK = r"\b(that|this|these|those|it|them|they|its|their)\b"
THAT_COUNTRY = (
    r"\b(?:that|this|the host) (?:country|Ally|nation|member)\b|\bthe host\b"
    r"|(?<=which of )(?:them|these|those|the \w+)\b"
)
THE_TABLES = r"\baccording to the (?:tables?|figures|data|spreadsheet)\b"
# Everyday words and what the texts say instead.
GLOSSARY = {r"\bhost(ed|s)?\b": "hospitality extended to us by"}


THE_HOST = r"the (?:country|Ally|nation|member) (?:that|which) (hosted (?:[\w'-]+ ){1,4}?summit)\b"


def split(question: str) -> list[str]:
    if match := re.search(THE_HOST, question, re.I):  # a question inside the question
        question = f"Who {match[1]}? {question.replace(match[0], 'that country')}"
    parts = re.split(
        rf"\?\s+|(?<=[a-z%0-9])\.\s+(?=[A-Z])|;\s+|,?\s+and\s+(?={QUESTION_WORD}\b)"
        rf"|,\s+(?={QUESTION_WORD}\b)",
        question.strip(),
    )
    return [p.strip(" ?.,") for p in parts if len(p.split()) > 2] or [question]


def plan_with_rules(question: str) -> list[Step]:
    steps: list[Step] = []
    before = ""
    for part in split(question):
        documents = named_documents(part)
        if years := re.findall(r"\b20\d\d\b", before):
            part = re.sub(r"\b(in )?(that|the same) year\b", f"in {years[-1]}", part, flags=re.I)
        points_back = re.search(rf"{POINTS_BACK}|\bhow many\b|{THE_TABLES}", part, re.I)
        if points_back and not figures.find_metric(part) and figures.find_metric(before):
            # "how many Allies met it in 2020": what "it" is stands in the part before
            part = f"{part}, {figures.label(figures.find_metric(before))}"
        if _is_about_figures(part, documents):
            steps += _figure_steps(part, documents, steps)
        else:
            query = part
            if before and not topic(part):  # "and what did the 2022 concept say?"
                query = f"{part} {' '.join(topic(before))}"
            for word, formal in GLOSSARY.items():
                if re.search(word, query, re.I):
                    query = f"{query}, {formal}"
            earlier = steps[-1].documents if steps else ()
            for only in [(d,) for d in documents] or [earlier]:
                if len(documents) > 1:  # "how do Lisbon and Wales differ on ...": ask each alone
                    asked = "how much" if re.search(r"\bhow m", part, re.I) else "what"
                    query = f"{_title(only[0])}: {asked} about {' '.join(topic(part))}"
                steps.append(Step("documents", query, only, carried=not documents))
        before = part
    return steps[:MAX_STEPS]


def _title(document: str) -> str:
    return next(title for i, title, _ in _names() if i == document)


def _is_about_figures(part: str, documents: tuple[str, ...]) -> bool:
    if re.search(THE_TABLES, part, re.I):
        return True
    if documents and re.search(r"\baccording to\b", part, re.I):
        return False
    if router().route(part) == "documents" or not figures.find_metric(part):
        return False
    # Outside the tables ("Austria in 2020") the figures tool says so. A question that names a
    # document and no country is about that document.
    return figures.readable(part) or bool(re.search(THAT_COUNTRY, part, re.I)) or not documents


def topic(part: str) -> list[str]:
    """The words of a question without question words, document names and "say", "agree" ..."""
    for _, title, names in _names():
        part = re.sub(rf"\b(?:{names}|{re.escape(title)})\b", " ", part, flags=re.I)
    empty = (
        r"(say|said|state|agree|decide|descri|mention|declar|communiqu|summit|concept|strateg|view"
        r"|differ|compar|between|accord|repeat|reaffirm|announc|kind|need|under|happen|much|many)"
    )
    words = re.findall(r"[^\W\d]\w+", part)
    skip = store.STOPWORDS | {"about", "where", "compare", "allies", "nato"}
    return [w for w in words if w.casefold() not in skip and not re.match(empty, w, re.I)]


def _figure_steps(part: str, documents: tuple[str, ...], before: list[Step]) -> list[Step]:
    start, steps = len(before), []
    if re.search(THAT_COUNTRY, part, re.I) and before:
        # "what did that country spend": the name comes from the step before
        return [Step("figures", re.sub(THAT_COUNTRY, f"#{start}", part, flags=re.I))]
    try:
        request = figures.parse(part)
    except figures.NoData:
        return [Step("figures", part)]
    if request.compare and request.threshold is None:
        # "how many Allies meet that guideline": the number comes from a document
        if documents or not any(s.tool == "documents" for s in before):
            about = figures.KEYWORDS.get(request.metric, "")
            query = f"guideline for defence spending, share of {about}: {part}"
            steps.append(Step("documents", query, documents[:1]))
            source = start + 1
        else:
            source = max(i for i, s in enumerate(before, 1) if s.tool == "documents")
        return [*steps, Step("figures", f"{part}, threshold #{source}%")]
    if request.operation != "values" and len(request.years) > 1:  # one answer per year
        without = re.sub(r",?\s*(and |in |from |to )*\b(19|20)\d\d\b", "", part)
        parts = [f"{without} in {y}" for y in request.years]
        return [step for p in parts for step in _figure_steps(p, (), before)]
    pairs = [(c, y) for c in request.countries for y in sorted(request.years)]
    if re.search(CHANGE, part, re.I) and len(pairs) == 2:
        label = figures.label(request.metric)
        steps = [Step("figures", f"{label}: {c} in {y}") for c, y in pairs]
        first, second = (2, 1) if len(request.years) == 2 else (1, 2)
        return [*steps, Step("calculator", f"#{start + first} - #{start + second}")]
    return [Step("figures", part)]


# --- planner with a model ----------------------------------------------------------------------

SYSTEM = """You plan the research for a question about NATO. Split it into the smallest number of \
steps. Each step uses one tool:
- documents: finds passages in the North Atlantic Treaty, the strategic concepts of 2010 and 2022 \
and the summit declarations from 2010 to 2026.
- figures: looks up one kind of number in NATO's defence expenditure tables 2014-2026, for named \
countries or for all Allies (count, highest, lowest, average).
- calculator: arithmetic on earlier results, written #1, #2.
Write every query so that it can be understood on its own. A figures query may use a number that \
an earlier step found, for example "at least #1%".

Question: What did Allies agree about cyber defence in Warsaw, and how much of its GDP did Estonia \
spend on defence in 2016?
{"steps": [{"tool": "documents", "query": "cyber defence at the Warsaw summit"}, {"tool": \
"figures", "query": "defence expenditure as a share of GDP: Estonia in 2016"}]}
Question: By how many percentage points did the share of GDP of Italy change from 2014 to 2020?
{"steps": [{"tool": "figures", "query": "defence expenditure as a share of GDP: Italy in 2014"}, \
{"tool": "figures", "query": "defence expenditure as a share of GDP: Italy in 2020"}, {"tool": \
"calculator", "query": "#2 - #1"}]}
Question: What does Article 4 of the treaty say?
{"steps": [{"tool": "documents", "query": "Article 4 of the North Atlantic Treaty"}]}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(TOOLS)},
                    "query": {"type": "string"},
                },
                "required": ["tool", "query"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}


def read_plan(text: str) -> list[Step]:
    try:
        listed = json.loads(text[text.index("{") : text.rindex("}") + 1])["steps"]
        steps = [Step(s["tool"], str(s["query"])) for s in listed][:MAX_STEPS]
    except (ValueError, KeyError, TypeError) as e:
        raise PlanError(f"not a plan: {e}") from e
    for number, step in enumerate(steps, 1):
        if step.tool not in TOOLS:
            raise PlanError(f"unknown tool {step.tool}")
        if any(int(r) >= number for r in re.findall(r"#(\d+)", step.query)):
            raise PlanError(f"step {number} needs a result that does not exist yet")
        if step.tool == "documents":
            step.documents = named_documents(step.query)
    if not steps:
        raise PlanError("empty plan")
    return steps
