import hashlib
import json
from pathlib import Path
import sys

def read(path):
    inputs, responses = [], []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        response = row["response"]
        assert isinstance(response, str) and response.strip()
        messages = row["messages"]
        assert messages[-1] == {"role": "assistant", "content": response}
        inputs.append({"messages": messages[:-1], "labels": row.get("labels")})
        responses.append(response)
    assert len(inputs) == 1000
    return inputs, responses

native, expected = read(sys.argv[1])
jittor, actual = read(sys.argv[2])
assert native == jittor, next(i for i,(a,b) in enumerate(zip(native,jittor)) if a != b)
serialized = json.dumps(native, ensure_ascii=False, sort_keys=True).encode()
print(json.dumps({"requests": len(native), "input_order_match": True,
                  "input_sha256": hashlib.sha256(serialized).hexdigest(),
                  "exact_response_matches": sum(a == b for a,b in zip(expected,actual))}))
