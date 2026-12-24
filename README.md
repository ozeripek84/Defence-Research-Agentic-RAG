# Defence Research Agentic RAG

> Not affiliated with, endorsed by or representing NATO. An independent portfolio project.
>
> **Data boundary:** the agent answers from documents and tables that NATO publishes for everyone on nato.int, and from nothing else. No classified, leaked or unattributed material, and nothing from anybody's work. The texts are not in this repository; a script downloads them from the source.

> Work in progress. The evaluation is not finished yet.

A research agent that splits a question into steps, picks a tool for each step (document search, a read-only query on expenditure tables, or a calculation), searches again when the evidence is weak, and checks every number in the answer against its source. Built with LangGraph and Qdrant.

## Data and licences

The code is MIT licensed. The data is not part of it.

`data/sources.yaml` lists 18 public texts (the 1949 treaty, two strategic concepts, the summit declarations from 2010 to 2026 and three related texts) and one spreadsheet, each with its address. `dra setup` downloads them from nato.int, one file per second, and notes the address and the date of each download in `data/raw/retrieved.json`.

NATO's [terms for the use of its content](https://www.nato.int/en/about-us/official-texts-and-resources/use-of-nato-content-and-brand), as read on 24 December 2026, say this:

- Material produced by NATO may not be sold or used for outside advertising or promotion.
- Republished content must be clearly credited to NATO.
- "Photos, videos and articles are released under the legally recognized terms of 'Fair Use'" to the press, academia, non-profits and the general public.
- Third parties need permission in advance to use the logo, the name or the emblems.

The terms do not say in so many words that the texts may be redistributed in a dataset. So this repository holds only the addresses, no text, no table, no logo. The tests run on a small invented corpus about countries that do not exist. Answers quote short passages and give the title and address of the source.
