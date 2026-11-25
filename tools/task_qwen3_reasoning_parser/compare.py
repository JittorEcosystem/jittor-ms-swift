"""Compare the two original example cases by response channels and answer."""
import json
from pathlib import Path
import re
import sys


def evaluate(path):
    text = path.read_text(errors="replace")
    _, nonstream, stream = re.split(
        r"=== (?:Non-streaming|Streaming) Inference Example ===", text
    )
    _, reasoning_and_answer = nonstream.split("=== Reasoning Content ===", 1)
    reasoning, answer_and_finish = reasoning_and_answer.split("=== Final Answer ===", 1)
    answer, finish = answer_and_finish.split("=== Finish Reason ===", 1)
    _, deltas_and_end = stream.split("=== Streaming Inference Results ===", 1)
    deltas, _ = deltas_and_end.split("=== Inference Complete ===", 1)
    parts = re.split(r"(Reasoning: |Content: )", deltas)
    channels = list(zip(parts[1::2], parts[2::2]))
    stream_reasoning = "".join(part for field, part in channels if field == "Reasoning: ")
    stream_answer = "".join(part for field, part in channels if field == "Content: ")
    clean_answer = answer.replace("*", "")
    return {
        "nonstream_reasoning": bool(re.search(r"Reasoning steps:\s*\S", reasoning)),
        "nonstream_answer": bool(re.search(
            r"\b9\.8\s+(?:is\s+)?(?:greater|larger)\b|\b9\.8\s*>\s*9\.11\b",
            clean_answer, re.I,
        )),
        "nonstream_stop": bool(re.search(r"^Reason: stop\s*$", finish, re.M)),
        "stream_reasoning": bool(re.search(r"[A-Za-z]{2}", stream_reasoning)),
        "stream_answer": bool(re.search(r"\b42\b", stream_answer)),
        "content_has_no_thinking_tags": not re.search(r"</?think>", answer + stream_answer),
        "stream_complete": True,
    }


reports = {str(path): evaluate(path) for path in map(Path, sys.argv[1:])}
print(json.dumps(reports, indent=2, ensure_ascii=False))
raise SystemExit(not reports or not all(all(report.values()) for report in reports.values()))
