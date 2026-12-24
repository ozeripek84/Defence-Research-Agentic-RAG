"""Every question leaves a trace: a JSON file in runs/, which can also be drawn."""

import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from defence_research import config
from defence_research.agent import Report


def save(report: Report) -> Path:
    config.RUNS_DIR.mkdir(exist_ok=True)
    words = "-".join(re.findall(r"\w+", report.question.lower())[:6])
    path = config.RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{words}.json"
    used = asdict(report.meter) | {"seconds": round(report.seconds, 2)}
    data = {
        "question": report.question,
        "status": report.status,
        "answer": report.answer,
        "used": used,
        "trace": report.trace,
        "evidence": [
            {"step": e.step, "passages": [h.passage.id for h in e.hits], "text": e.text}
            for e in report.evidence
        ],
    }
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def mermaid(question: str, trace: list[dict]) -> str:
    """The trace as a Mermaid flowchart."""

    def box(text: str, limit: int = 130) -> str:
        text = re.sub(r"#(\d+)", r"[result of step \1]", text.replace('"', "'"))
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"

    lines = ["flowchart TD", f'  q(["{box(question, 200)}"])']
    previous = "q"
    for number, event in enumerate(trace):
        name = f"n{number}"
        if event["node"] == "plan":
            steps = "<br>".join(f"{i}. {box(s)}" for i, s in enumerate(event["steps"], 1))
            text = f"<b>plan</b><br>{steps}"
        elif event["node"] == "act" and "stopped" not in event:
            found = "" if event["found"] else "not enough: "
            text = f"<b>step {event['step']}, {event['tool']}</b><br>{box(event['query'])}"
            text += f"<br><i>{found}{box(event['result'])}</i>"
        elif event["node"] == "rewrite":
            text = f"<b>search again</b><br>{box(event['query'])}"
        elif event["node"] == "write":
            text = f"<b>write</b><br>{box(event.get('draft') or event.get('failed', ''))}"
        elif event["node"] == "check":
            verdict = "; ".join(event["problems"]) or "every number and source is covered"
            text = f"<b>check</b><br>{box(verdict)}<br>answer written by {event['written_by']}"
        else:
            text = f"<b>stopped</b><br>{event['stopped']}"
        lines += [f'  {name}["{text}"]', f"  {previous} --> {name}"]
        previous = name
    return "\n".join(lines)
