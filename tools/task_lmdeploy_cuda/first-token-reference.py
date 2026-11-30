from itertools import islice
import json
from pathlib import Path
import sys

import torch
from swift.infer_engine import InferRequest, RequestConfig

backend, result_file, output_path = sys.argv[1:]
assert torch.cuda.is_available()
model = "Qwen/Qwen2.5-1.5B-Instruct"
with Path(result_file).open() as stream:
    rows = [json.loads(line) for line in islice(stream, 4)]
assert len(rows) == 4
entries = [InferRequest(messages=[{"role": item["role"], "content": item["content"]}
                                  for item in row["messages"][:-1]]) for row in rows]
if backend == "native-torch":
    from swift.infer_engine import TransformersEngine
    assert "jittor" not in sys.modules
    engine = TransformersEngine(model, torch_dtype=torch.bfloat16, max_batch_size=4)
    assert str(next(engine.model.parameters()).device).startswith("cuda")
else:
    from swift.infer_engine import LmdeployEngine
    engine = LmdeployEngine(model)
    assert engine.engine.backend == "turbomind"

request = RequestConfig(max_tokens=1, temperature=0, top_p=1, repetition_penalty=1,
                        return_details=True, logprobs=True, top_logprobs=5, seed=42)
responses = engine.infer(entries, request)
records = []
for result in responses:
    ids = result.choices[0].token_ids
    assert ids
    records.append({"prompt_token_ids": result.prompt_token_ids,
                    "token_id": ids[0], "returned_token_ids": ids,
                    "completion_tokens": result.usage.completion_tokens,
                    "logprobs": result.choices[0].logprobs})
assert len(records) == 4
Path(output_path).write_text(json.dumps(records, ensure_ascii=False) + "\n")
