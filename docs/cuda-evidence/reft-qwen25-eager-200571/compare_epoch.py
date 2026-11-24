import json, sys, math, hashlib
from pathlib import Path
import numpy as np
receipt = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
native = next(Path(p) for p in receipt["sha256"] if p.endswith(".microbatches.jsonl"))
assert hashlib.sha256(native.read_bytes()).hexdigest() == receipt["sha256"][str(native)]
candidate = out.with_suffix(".microbatches.jsonl")
def load(p):
    return [json.loads(row) for row in p.read_text().splitlines()]
a, b = load(native), load(candidate)
assert len(a) == len(b) == 1000
for i,(x,y) in enumerate(zip(a,b)):
    for key in ("input_ids","labels","attention_mask","optimizer_step_before"):
        assert x[key] == y[key], (i,key)
loss = np.asarray([[x["loss"],y["loss"]] for x,y in zip(a,b)])
assert np.isfinite(loss).all()
checkpoint, = out.glob("*/checkpoint-63")
state = json.loads((checkpoint/"trainer_state.json").read_text())
assert state["global_step"] == 63 and math.isclose(state["epoch"],1.0)
assert len(list((checkpoint/"reft").glob("intkey_*.bin"))) == 28
print(json.dumps({"microbatches":len(b),"updates":63,"loss_max_abs":float(np.max(np.abs(loss[:,0]-loss[:,1]))),"checkpoint":str(checkpoint)},indent=2),flush=True)
np.testing.assert_allclose(loss[:,0],loss[:,1],rtol=0.02,atol=0.02)
