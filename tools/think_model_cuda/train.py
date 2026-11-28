"""Run a pinned Swift training recipe with a CUDA-only Jittor candidate."""

import argparse
import runpy
import sys

import torch


MODELS = {
    'qwen3_demo1': 'Qwen/Qwen3-8B',
    'qwen3_demo2': 'Qwen/Qwen3-8B',
    'deepseek_r1': 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('backend', choices=('pytorch', 'jittor'))
    parser.add_argument('recipe', choices=MODELS)
    args, swift_args = parser.parse_known_args()

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert swift_args[swift_args.index('--model') + 1] == MODELS[args.recipe]
    assert swift_args[swift_args.index('--max_length') + 1] == '2048'
    sys.argv[1:] = swift_args

    if args.backend == 'pytorch':
        runpy.run_module('swift.cli.sft', run_name='__main__', alter_sys=True)
        return

    import jittor as jt
    from jittor._runtime import forbid_backend_fallbacks

    assert jt.flags.use_cuda
    before = jt.core.backend_fallback_count()
    with forbid_backend_fallbacks():
        runpy.run_module('swift.cli.sft', run_name='__main__', alter_sys=True)
    assert jt.core.backend_fallback_count() == before
    print('THINK_ZERO_BACKEND_FALLBACKS', flush=True)


if __name__ == '__main__':
    main()
