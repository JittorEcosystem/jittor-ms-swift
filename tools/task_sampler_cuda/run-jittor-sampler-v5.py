"""Observe the pinned sampling workflow without changing its candidates or rewards."""
from collections import Counter
from pathlib import Path
import functools
import json
import os
import runpy
import sys

import jittor as jt

if __name__ == "__main__":
    from swift.pipelines.sampling.vanilla_sampler import VanillaSampler

    from swift.model.register import ModelLoader

    load_model = ModelLoader.get_model

    @functools.wraps(load_model)
    def with_legacy_prm_padding(self, model_dir, config, processor, model_kwargs):
        if type(config).__name__ == "Qwen2RMConfig":
            # Transformers 4 PretrainedConfig default. Preserve an explicit model value.
            if not hasattr(config, "pad_token_id"):
                config.pad_token_id = None
            # Reserve the first GPU of Swift's official reward-model group.
            model_kwargs = dict(model_kwargs, device_map={"": "cuda:2"})
            print("JITTOR_PRM_DEVICE cuda:2", flush=True)
        return load_model(self, model_dir, config, processor, model_kwargs)

    ModelLoader.get_model = with_legacy_prm_padding
    counts = Counter()
    generate = VanillaSampler.generate

    @functools.wraps(generate)
    def observe_generation(self, data):
        rows = generate(self, data)
        assert len(rows) == 4 and all(len(row["choices"]) == 4 for row in rows)
        counts["prompts"] += len(rows)
        counts["candidates"] += sum(len(row["choices"]) for row in rows)
        return rows

    def observe_scores(name):
        method = getattr(VanillaSampler, name)

        @functools.wraps(method)
        def wrapped(self, requests, ground_truth):
            assert len(requests) == 5
            values, mask = method(self, requests, ground_truth)
            assert len(values) == len(mask) == 5
            counts[name] += 1
            return values, mask

        setattr(VanillaSampler, name, wrapped)

    VanillaSampler.generate = observe_generation
    observe_scores("get_orm_score")
    observe_scores("get_prm_score")
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        runpy.run_path(str(Path(__file__).with_name("run-sampler-cache-compat-v4.py")), run_name="__main__")
    assert counts == {"prompts": 16, "candidates": 64, "get_orm_score": 16, "get_prm_score": 16}, counts
    assert int(jt.core.backend_fallback_count()) == 0
    (Path(os.environ["SAMPLER_RUN_DIR"]) / "coverage.json").write_text(json.dumps(counts, sort_keys=True))
    print("JITTOR_SAMPLE_COVERAGE_PASS", counts, flush=True)
