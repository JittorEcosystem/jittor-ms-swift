"""Check matched Swift requests and response coverage without comparing sampling text."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def rows_receipt(path, expected):
    lines = path.read_text().splitlines()
    assert len(lines) == expected, (path, len(lines), expected)
    requests = Counter()
    responses = []
    for line in lines:
        row = json.loads(line)
        response = row["response"]
        assert isinstance(response, str) and response.strip(), path
        messages = row["messages"]
        assert messages[-1] == {"role": "assistant", "content": response}, path
        request = {"messages": messages[:-1], "labels": row.get("labels")}
        key = json.dumps(request, ensure_ascii=False, sort_keys=True)
        requests[hashlib.sha256(key.encode()).hexdigest()] += 1
        responses.append(response.strip())
    return requests, responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("jittor", type=Path)
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    reference, reference_responses = rows_receipt(args.native, args.samples)
    candidate, candidate_responses = rows_receipt(args.jittor, args.samples)
    assert reference == candidate, (reference - candidate, candidate - reference)
    print(json.dumps({
        "matched_requests": sum(reference.values()),
        "distinct_request_keys": len(reference),
        "pytorch_nonempty": len(reference_responses),
        "jittor_nonempty": len(candidate_responses),
    }))


if __name__ == "__main__":
    main()
