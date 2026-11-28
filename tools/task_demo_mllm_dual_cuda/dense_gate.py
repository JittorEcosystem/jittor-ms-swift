import sys
from pathlib import Path
import numpy as np
import torch
from flash_attn import flash_attn_func

mode, result = sys.argv[1:]
result = Path(result)
for i in range(2):
    for n, m in ((78, 78), (1, 79)):
        rng = np.random.default_rng(42)
        def value(count, heads):
            return torch.tensor(rng.normal(0, 0.3, (1, heads, count, 128)).astype("float32"),
                                dtype=torch.bfloat16, device=f"cuda:{i}").transpose(1, 2)
        q, k, v = value(n, 28), value(m, 4), value(m, 4)
        with torch.no_grad():
            out = flash_attn_func(q, k, v, causal=True).float().cpu().numpy()
        assert np.isfinite(out).all()
        path = result / f"dense-{i}-{n}.npy"
        if mode == "native":
            np.save(path, out)
        else:
            ref = np.load(path)
            print("DENSE_DIFF", i, n, m, float(np.max(abs(ref-out))), flush=True)
            np.testing.assert_allclose(out, ref, atol=0.006, rtol=0.02)
print("DENSE_PASS", mode, flush=True)
