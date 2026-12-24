"""dra setup | dra ask "question" [--no-model] [--draw]"""

import argparse

from defence_research import agent, config, sources, store, trace


def setup() -> None:
    print("Downloading NATO's public texts and tables from nato.int ...")
    sources.download()
    sources.prepare()
    print("Building the search index (about two minutes) ...")
    print(f"  {store.build()} passages in Qdrant")


def ask(question: str, use_model: bool, draw: bool) -> None:
    if not (config.DATA / "index").exists():
        raise SystemExit("Run `dra setup` first.")
    report = agent.Agent(use_model=use_model).ask(question)
    path = trace.save(report)
    print(report.answer)
    m = report.meter
    print(
        f"\n{report.status} · {m.tool_calls} tool calls · {m.model_calls} model calls · "
        f"{m.tokens} tokens · ${m.usd:.4f} · {report.seconds:.1f} s · runs/{path.name}"
    )
    if draw:
        print("\n" + trace.mermaid(question, report.trace))


def main() -> None:
    parser = argparse.ArgumentParser(prog="dra", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="download the public sources and build the index")
    p = commands.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--no-model", action="store_true", help="answer in quotes, without a model")
    p.add_argument("--draw", action="store_true", help="print the trace as a Mermaid chart")
    args = parser.parse_args()
    if args.command == "setup":
        setup()
    else:
        ask(args.question, not args.no_model, args.draw)


if __name__ == "__main__":
    main()
