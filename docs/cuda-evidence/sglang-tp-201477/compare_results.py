"""Verify that native and Jittor SGLang processed the same original TP inputs."""
import hashlib
import json
from pathlib import Path
import sys

native_path, candidate_path = map(Path, sys.argv[1:])

def read_results(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2000, (path, len(rows))
    inputs, answers = [], []
    for row in rows:
        messages = row["messages"]
        answer = row["response"]
        assert isinstance(answer, str) and answer.strip(), path
        assert messages[-1] == {"role": "assistant", "content": answer}, path
        inputs.append((messages[:-1], row["labels"]))
        answers.append(answer)
    return inputs, answers

native_inputs, native_answers = read_results(native_path)
candidate_inputs, candidate_answers = read_results(candidate_path)
assert native_inputs == candidate_inputs
canonical = json.dumps(native_inputs, ensure_ascii=False, sort_keys=True).encode()
print(json.dumps({"count": len(native_inputs), "ordered_input_sha256": hashlib.sha256(canonical).hexdigest(),
                  "native_nonempty": len(native_answers), "jittor_nonempty": len(candidate_answers),
                  "identical_sampled_answers": sum(left == right for left, right in zip(native_answers, candidate_answers))}))
