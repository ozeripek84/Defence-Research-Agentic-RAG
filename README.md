# Defence Research Agentic RAG

[![CI](https://github.com/ozeripek84/Defence-Research-Agentic-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/ozeripek84/Defence-Research-Agentic-RAG/actions/workflows/ci.yml)

> Not affiliated with, endorsed by or representing NATO. An independent portfolio project, not an employer's system or data.
>
> **Data boundary:** the agent answers from documents and tables that NATO publishes for everyone on nato.int, and from nothing else. No classified, leaked or unattributed material, and nothing from anybody's work. The texts are not in this repository; a script downloads them from the source.

"Which spending guideline did Allies agree in Wales, and how many of them met it in 2024?" needs a sentence from a declaration and a count from a table, and the count depends on the sentence. A single search returns passages that look like the question, so one half is often missing, and a language model may fill the gap with a number of its own.

This agent splits the question, sends each part to the right tool, searches again when the evidence is weak, and shows a number only if it is in a source.

## Purpose

- **The problem.** An agent has many parts that can fail, and its answer still sounds good. "It looks right" is not a test.
- **The data.** Questions about texts and tables that NATO publishes for everyone, each with the tools, the evidence and the key facts that it needs. Some of them have no answer in the sources.
- **The method.** The agent against one plain search with the same models, each part checked on its own, two controls that break the agent on purpose, and a second set of questions that nobody had used for repairs.
- **What I learned.** An agent pays off when a question needs two sources. A check in code stops invented numbers, but not wrong statements. And a score on questions that were used for repairs looks better than it should.

[walkthrough.ipynb](walkthrough.ipynb) teaches the way there step by step: the measures by hand, the agent live on an invented corpus, the small classifier that chooses the tool, and what 48 questions can prove. `uv run --group notebook jupyter lab walkthrough.ipynb` opens it; no language model and no NATO text is needed.

```mermaid
flowchart LR
  Q([question]) --> P[plan<br/>split, choose tools]
  P --> A{next step}
  A --> D[document search<br/>Qdrant, 1,023 passages]
  A --> F[figures<br/>read-only SQLite, 5,909 values]
  A --> C[calculator]
  D --> G{enough evidence?}
  G -- no --> R[rewrite the search] --> D
  G -- yes --> A
  F --> A
  C --> A
  A -- all steps done --> W[write]
  W --> K{every number<br/>and source covered?}
  K -- yes --> O([answer with sources])
  K -- no --> X[quote the evidence instead] --> O
```

The flow is a [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) state graph. Passages are in a local [Qdrant](https://qdrant.tech/) collection with a dense and a keyword vector each.

## Results

**The model is small, on purpose.** The answers were written by `qwen2.5:0.5b`, a very small model that runs on a laptop, so the method carries the score: the same model gets 29 of 48 right in all three runs with the agent and 6 with a single search. When the agent only quotes its evidence and no model writes, it gets 37. I expect a stronger model to write better than this one, but that was not measured.

48 questions, written after the agent was finished and committed before the first run. "Plain RAG" is one search and one model call, with the same embedding model, grader, threshold and language model; the tables are written out as passages so that it can find the figures too. It gets eight passages; the agent gets four per search, plus the rest of the best paragraph if that is stored in parts.

### Finding the evidence (no language model involved)

<!-- evidence -->
| Question needs | All evidence found: agent | plain RAG | Agent: right tools |
| --- | ---: | ---: | ---: |
| one document | 14 of 14 | 13 of 14 | 13 of 14 |
| the tables | 8 of 10 | 8 of 10 | 10 of 10 |
| **two sources** | 11 of 14 | 7 of 14 | 14 of 14 |
| half of it has no answer | 2 of 2 | 1 of 2 | 2 of 2 |
| all | 35 of 40 | 29 of 40 | 39 of 40 |

Of the 8 questions without an answer in the sources, the agent returned nothing for 7 and plain RAG for 2.
Only the agent had all the evidence in 9 questions, only plain RAG in 3 (exact paired test: p = 0.15, so chance is not ruled out).
<!-- /evidence -->

The gain is where it was expected, in questions that need two sources, and in saying "not found". With 40 questions the difference in evidence is an indication, not a proof.

### Answers with a small local model

The model is `qwen2.5:0.5b` (0.4 GB). It is weak, and these rows say more about it than about the agent. Correct means that all key facts are in the answer.

<!-- answers -->
| Correct answers, 48 questions | Each run | In all three runs | Two sources, in all runs | Answers with a number that is in no source |
| --- | ---: | ---: | ---: | ---: |
| Agent, quotes, no model | 37 | same every time | 8 of 14 | 0 of 48 |
| Agent, `qwen2.5:0.5b` writes | 30 / 33 / 33 | 29 | 7 of 14 | 0 of 144 |
| Plain RAG, `qwen2.5:0.5b` writes | 12 / 9 / 8 | 6 | 0 of 14 | 18 of 144 |

Right in all three runs, both with the model: agent 29, plain RAG 6 (exact paired test: p < 0.001, more than chance).

In 144 runs of the agent the model wrote 120 texts. The check refused 59 of them, and the agent quoted its evidence instead. Of the 61 texts that passed, none has a number without a source, but 31 miss a key fact or are wrong in another way.
<!-- /answers -->

### What it costs

<!-- cost -->
| Per question | Tool calls | Model calls | Tokens | Median time | Median, two sources | Slowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent, quotes, no model | 1.6 | 0.0 | 0 | 3.0 s | 4.1 s | 17.4 s |
| Agent, model writes | 1.6 | 1.0 | 666 | 3.9 s | 8.0 s | 25.3 s |
| Plain RAG, model writes | 1.0 | 0.9 | 1,646 | 8.0 s | 12.5 s | 39.7 s |
<!-- /cost -->

The local model is free. Times are from one run on a laptop at low priority with other programs open; the three systems took turns, question by question.

### Every number against its source

<!-- source -->
In 98 questions the answers showed 60 figures from the tables. 0 of them differ from the spreadsheet, which a separate script reads again. The database had 5,909 rows before and 5,909 after, and its checksum did not change.
<!-- /source -->

### What each part does

The two controls break the agent on purpose; if the score did not fall, the evaluation would be worthless.

<!-- controls -->
| Change | All evidence found | Right tools | Correct |
| --- | ---: | ---: | ---: |
| **the agent** | 35 of 40 | 39 of 40 | 37 of 48 |
| control: passages of another question | 12 of 40 | 39 of 40 | 18 of 48 |
| control: router inverted | 18 of 40 | 17 of 40 | 21 of 48 |
| meaning only | 34 of 40 | 39 of 40 | 37 of 48 |
| words only | 33 of 40 | 39 of 40 | 35 of 48 |
| without the document filter | 34 of 40 | 39 of 40 | 31 of 48 |
| without a second search | 34 of 40 | 39 of 40 | 36 of 48 |
| agent, `qwen2.5:0.5b` plans and writes | 25 of 40 | 32 of 40 | 26 of 48 |
<!-- /controls -->

### Before and after repairs

The first 50 questions showed real defects. They were repaired with these questions in view, so the first set cannot say how the agent does on new questions. That is why there is a second set.

<!-- first_set -->
| Agent, quotes | Correct | All evidence found | Two sources |
| --- | ---: | ---: | ---: |
| First set, first run | 34 of 50 | 30 of 42 | 8 of 16 |
| First set, after the repairs | 45 of 50 | 41 of 42 | 15 of 16 |
| **New set, one run** | 37 of 48 | 35 of 40 | 11 of 14 |
<!-- /first_set -->

## One question, step by step

Every question leaves such a trace in `runs/`.

<!-- example -->
```mermaid
flowchart TD
  q(["Who hosted the Warsaw summit, and what share of GDP did that country spend on defence in 2024?"])
  n0["<b>plan</b><br>1. documents: Who hosted the Warsaw summit, hospitality extended to us by<br>2. figures: what share of GDP did [result of step 1] spend on defence in 2024"]
  q --> n0
  n1["<b>step 1, documents</b><br>Who hosted the Warsaw summit, hospitality extended to us by<br><i>Warsaw Summit Communiqué, paragraph 139: We express our appreciation for the generous hospitality extended to us by the …</i>"]
  n0 --> n1
  n2["<b>step 2, figures</b><br>what share of GDP did [result of step 1] spend on defence in 2024<br><i>defence expenditure as a share of GDP: Poland, 2024: 3.75%</i>"]
  n1 --> n2
  n3["<b>write</b><br>Warsaw Summit Communiqué, paragraph 139: We welcome the joint declaration issued here in Warsaw by the NATO Secretary General, …"]
  n2 --> n3
  n4["<b>check</b><br>leaves out sources: [1]<br>answer written by code"]
  n3 --> n4
```
<!-- /example -->

## Run it

You need [uv](https://docs.astral.sh/uv/) and, for written answers, [Ollama](https://ollama.com/) with `ollama pull qwen2.5:0.5b`.

```bash
git clone https://github.com/ozeripek84/Defence-Research-Agentic-RAG && cd Defence-Research-Agentic-RAG
uv sync && uv run dra setup
uv run dra ask "Who hosted the Warsaw summit, and what share of GDP did that country spend on defence in 2024?"
```

`dra setup` downloads the sources from nato.int, two small search models (56 MB) and builds the index, about three minutes. Add `--no-model` to get quotes without a language model and `--draw` to print the trace as a chart. `uv run pytest` needs none of the downloads from nato.int. `uv run python evals/run.py --list` shows the evaluation runs.

### Bring your own model

The default is a free local model. Copy `.env.example` to `.env` to use another one:

```bash
# any endpoint that speaks the OpenAI API
LLM_PROVIDER=openai
LLM_MODEL=<model name>
OPENAI_BASE_URL=https://<endpoint>/v1
OPENAI_API_KEY=<key>

# or Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=claude-opus-5-6
ANTHROPIC_API_KEY=<key>
```

The tables above were measured with `qwen2.5:0.5b`. To measure another model: `uv run python evals/run.py agent-model baseline-model`. The three provider paths are tested against a fake server, not with a paid account.

## Design decisions

**The plan is made before any document is read, and no tool can change anything.** A sentence in a document can therefore never start a tool. Passages that talk to a language model ("ignore all previous instructions") are dropped, and answers with a link are refused, because links are added by code. The tests switch the filter off and use a model that obeys such text, to see what the other barriers do.

**No free SQL.** The figures tool turns a question into one fixed query with bound parameters and one of six operations (values, count, list, highest, lowest, average), on a connection opened read-only.

**Limits are in code.** Tool calls, model calls, tokens and dollars per question are counted before each call. When a limit is reached, the agent says so and shows what it has.

**A tool that fails is a result.** The error goes into the answer ("the documents tool failed"), and nothing is written about that part.

**Rules plan, not the model.** The default planner splits the question with rules, and a small classifier trained on 44 example lines chooses the tool. The planner with a language model is one setting away; the table above shows what the small model makes of it.

## What did not work

- **The similarity score as a judge of evidence.** "What does the Lisbon declaration say about ISIL?" resembles every passage of the Lisbon declaration, which never mentions ISIL. A cross-encoder alone made the same mistake. Grading the topic ("ISIL") separately and taking the mean of both grades solved it on the development questions.
- **Catching wrong statements by word overlap.** The small model wrote that the 2010 strategic concept calls Russia a direct threat; the 2022 one does. 82% of the words were in the source, so the check was dropped. The number check cannot see such errors either.
- **Letting the small model write.** Its own words are right less often than plain quotes of the same evidence. With this model, `--no-model` is the better choice.
- **A second search and a second kind of search vector add little.** Without the second search, and with embeddings alone, the agent finds almost as much; see the table above.

## Limits

- The author wrote the questions and the planner. Most subjects of the second set come from a random draw of passages and table cells, which limits this bias but does not remove it.
- The rules know the usual wording of English questions of this kind. In the new set they missed "Norwegian" (they know "Norway"), "what part of the budget went to personnel" and "it" for a country found one step earlier.
- A question that a document touches but does not answer ("Who was Secretary General when ...?") can get a quote that does not help.
- Web search is an interface with a recorded provider for the tests. **Not connected**, not measured.
- Not measured: long conversations, a large hosted model, more than one user at a time.
- The figures are NATO's estimates for the last two years, and earlier years are revised in each edition. The Warsaw communiqué of 2016 counts five Allies at 2% of GDP; the tables of 2026 count four for that year.

## Tools

Python 3.12 · LangGraph (state graph, limits, second search) · Qdrant in local mode (dense and keyword vectors, rank fusion, filters) · ONNX Runtime with bge-small-en-v1.5 and ms-marco-MiniLM-L-6-v2 · SQLite · Ollama, OpenAI-compatible and Anthropic clients · pytest, Ruff, uv, GitHub Actions

## Data and licences

The code is MIT licensed. The data is not part of it.

`data/sources.yaml` lists 18 public texts (the 1949 treaty, two strategic concepts, the summit declarations from 2010 to 2026 and three related texts) and one spreadsheet, [Defence Expenditures of NATO Countries (2014-2026)](https://www.nato.int/content/dam/nato/webready/documents/finance/def-exp-2026-en.xlsx), each with its address. `dra setup` downloads them, one file per second, and notes the address and the date of each download in `data/raw/retrieved.json`. The results here are from files downloaded on 24 December 2026.

NATO's [terms for the use of its content](https://www.nato.int/en/about-us/official-texts-and-resources/use-of-nato-content-and-brand), as read on that day, say this:

- Material produced by NATO may not be sold or used for outside advertising or promotion.
- Republished content must be clearly credited to NATO.
- "Photos, videos and articles are released under the legally recognized terms of 'Fair Use'" to the press, academia, non-profits and the general public.
- Third parties need permission in advance to use the logo, the name or the emblems.

The terms do not say in so many words that the texts may be redistributed in a dataset. So this repository holds only the addresses, no text collection, no table, no logo; `dra setup` fetches the files from the source, and CI fails if anything but the two lists is committed under `data/`. The tests run on a small invented corpus about countries that do not exist. Answers quote short passages and name the source.

Search models: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache 2.0). Language model: [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
