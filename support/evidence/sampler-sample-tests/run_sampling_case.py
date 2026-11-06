#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path

import jittor as jt


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(os.environ["SAMPLER_SOURCE_DIR"])
    output_dir = Path(os.environ["SAMPLER_OUTPUT_DIR"])
    model_path = os.environ["SAMPLER_MODEL"]
    prompt_path = root / "prompts.jsonl"
    config_path = root / "sampling-local.yaml"
    output_dir.mkdir(parents=True, exist_ok=False)

    import yaml

    from swift import __version__ as swift_version
    from swift.arguments import SamplingArguments
    from swift.infer_engine import TransformersEngine
    from swift.pipelines.sampling.sampling import SwiftSampling
    from swift.pipelines.sampling.utils import get_messages_md5

    with open(config_path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["model"] = model_path
    config["dataset"] = str(prompt_path)
    config["output_dir"] = str(output_dir)

    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        import torch

        assert torch.cuda.is_available(), "CUDA is not active in the Jittor Torch shim"
        assert str(torch.__file__).startswith(os.environ["SAMPLER_EXPECTED_TORCH_ROOT"]), torch.__file__

        fallback_before = int(jt.core.backend_fallback_count())
        args = SamplingArguments(**config)
        pipeline = SwiftSampling(args)
        assert pipeline.args.sampler_type == "sample"
        assert pipeline.args.sampler_engine == "transformers"
        assert pipeline.args.prm_model is None and pipeline.args.orm_model is None
        assert isinstance(pipeline.sampler.infer_engine, TransformersEngine)

        source_rows = list(pipeline._get_dataset())
        assert len(source_rows) == 2, f"expected 2 prompts, got {len(source_rows)}"
        expected_by_id = {}
        for row in source_rows:
            prompt_id = get_messages_md5(row)
            assert prompt_id not in expected_by_id, "fixed prompts must have distinct IDs"
            messages = row["messages"]
            assert len(messages) == 2
            assert messages[0]["role"] == "user"
            assert messages[1]["role"] == "assistant"
            expected_by_id[prompt_id] = {
                "user": messages[0]["content"],
                "source_fields": sorted(set(row) | {"id"}),
            }

        pipeline.main()

        result_path = output_dir / args.output_file
        output_rows = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(output_rows) == 4, f"expected 4 JSONL outputs, got {len(output_rows)}"
        counts = {prompt_id: 0 for prompt_id in expected_by_id}
        for row in output_rows:
            prompt_id = row.get("id")
            assert prompt_id in expected_by_id, f"unknown output prompt ID: {prompt_id}"
            counts[prompt_id] += 1
            assert sorted(row) == expected_by_id[prompt_id]["source_fields"], row.keys()
            messages = row["messages"]
            assert len(messages) == 2, messages
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] == expected_by_id[prompt_id]["user"]
            assert messages[1]["role"] == "assistant"
            assert isinstance(messages[1]["content"], str) and messages[1]["content"].strip()
        assert set(counts.values()) == {2}, counts

        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before, (fallback_before, fallback_after)
        receipt = {
            "status": "passed",
            "classification": "local_asset_config_adaptation",
            "repository_commit": os.environ["SAMPLER_REPOSITORY_COMMIT"],
            "pipeline": "SwiftSampling.main -> VanillaSampler -> TransformersEngine",
            "model": model_path,
            "model_sha256": sha256(os.path.join(model_path, "model.safetensors")),
            "swift_version": swift_version,
            "device": "cuda",
            "sampler_engine": args.sampler_engine,
            "sampler_type": args.sampler_type,
            "prm_model": args.prm_model,
            "orm_model": args.orm_model,
            "torch_module": torch.__file__,
            "source_prompt_count": len(source_rows),
            "sequences_per_prompt": args.num_return_sequences,
            "output_rows": len(output_rows),
            "rows_per_prompt_id": counts,
            "output_fields_by_prompt_id": {key: expected_by_id[key]["source_fields"] for key in expected_by_id},
            "fallback_before": fallback_before,
            "fallback_after": fallback_after,
            "fallback_delta": fallback_after - fallback_before,
            "output_file": str(result_path),
            "output_file_sha256": sha256(result_path),
            "prompt_fixture_sha256": sha256(prompt_path),
            "config_sha256": sha256(config_path),
            "checkpoint_saved": False,
        }
        (output_dir / "sampling-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
