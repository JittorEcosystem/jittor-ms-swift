"""Fresh-process CUDA reload check for a converted public PiSSA/OLoRA adapter."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--probe-inputs", required=True)
    parser.add_argument("--expected-logits", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools" / "training"))
    from runtime_identity import framework_identity, import_torch_shim, validate_framework_identity

    expected_commit = json.loads((root / "compatibility.json").read_text())["framework_source_commit"]
    source_root = Path(__import__("os").environ["C29_CORE_SOURCE_PATH"]).resolve()
    torch, jt = import_torch_shim()
    import jittor.compat as compat

    identity = framework_identity(jt, compat, expected_commit, source_root)
    from peft import PeftModel
    from swift.model import get_model_processor

    with ExitStack() as stack:
        stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback="error"))
        base, processor = get_model_processor(
            args.model, load_model=True, download_model=False,
            task_type="causal_lm", torch_dtype=torch.float32,
        )
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
        model.eval()
        probe = np.load(args.probe_inputs, allow_pickle=False)
        tensors = {k: torch.tensor(probe[k], device="cuda", dtype=torch.long) for k in probe.files}
        with torch.no_grad():
            actual = model(**tensors).logits
        jt.sync_all()
        actual_array = actual.detach().float().cpu().numpy()
        expected = np.load(args.expected_logits, allow_pickle=False)["logits"]
        if not np.isfinite(actual_array).all() or actual_array.shape != expected.shape:
            raise RuntimeError("reloaded logits are non-finite or have a different shape")
        diff = np.abs(actual_array - expected)
        max_abs = float(diff.max())
        if max_abs > 1e-4:
            raise RuntimeError(f"fresh-process reload mismatch: max_abs={max_abs}")
        validate_framework_identity(identity, expected_commit, source_root)
        fallback = int(jt.core.backend_fallback_count())
        if fallback != 0:
            raise RuntimeError(f"unexpected backend fallback count: {fallback}")
        Path(args.output).write_text(json.dumps({
            "adapter": args.adapter,
            "model": args.model,
            "shape": list(actual_array.shape),
            "max_abs_logit_error": max_abs,
            "backend_fallback_count": fallback,
            "status": "passed",
        }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
