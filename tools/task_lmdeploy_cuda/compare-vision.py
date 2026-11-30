import hashlib
import json
from pathlib import Path
import re
import sys

def read(path):
    inputs = []
    responses = []
    matches = 0
    bounded_matches = 0
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        response = row["response"]
        assert isinstance(response, str) and response.strip()
        messages = row["messages"]
        assert messages[-1] == {"role": "assistant", "content": response}
        assert row.get("images"), "image payload missing"
        request = {"messages": messages[:-1], "labels": row.get("labels"), "images": row["images"]}
        wire = json.dumps(request, ensure_ascii=False, sort_keys=True)
        wire = re.sub(r"/tmp/swift-lmdeploy-[0-9]+/", "<job-root>/", wire)
        inputs.append(hashlib.sha256(wire.encode()).hexdigest())
        responses.append(response)
        label = row.get("labels")
        assert isinstance(label, str) and label.strip()
        matches += response.strip() == label.strip()
        boundary_pattern = r"(?<![A-Za-z0-9])" + re.escape(label.strip()) + r"(?![A-Za-z0-9])"
        bounded_matches += bool(re.search(boundary_pattern, response, re.IGNORECASE))
    assert len(inputs) == 1000, (path, len(inputs))
    assert len(set(inputs)) == len(inputs)
    return inputs, responses, matches, bounded_matches

native, expected, native_matches, native_bounded = read(sys.argv[1])
candidate, actual, candidate_matches, candidate_bounded = read(sys.argv[2])
assert native == candidate, next(i for i,(a,b) in enumerate(zip(native,candidate)) if a != b)
print(json.dumps({"requests": len(native), "image_input_order_match": True,
                  "input_sha256": hashlib.sha256("".join(native).encode()).hexdigest(),
                  "exact_response_matches": sum(a == b for a,b in zip(expected,actual)),
                  "native_label_matches": native_matches, "jittor_label_matches": candidate_matches,
                  "native_label_boundary_matches": native_bounded,
                  "jittor_label_boundary_matches": candidate_bounded}))
