"""Check that a three-step Swift LoRA run updated and saved its adapter."""

import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    checkpoints = list(args.output.glob('*/checkpoint-3/adapter_model.safetensors'))
    assert len(checkpoints) == 1, checkpoints
    checkpoint = checkpoints[0]
    state = json.loads(checkpoint.with_name('trainer_state.json').read_text())
    assert state['global_step'] == 3, state['global_step']
    evaluation = [row['eval_loss'] for row in state['log_history'] if 'eval_loss' in row]
    assert evaluation and math.isfinite(evaluation[-1]), evaluation

    with safe_open(checkpoint, framework='pt', device='cpu') as archive:
        weights = [archive.get_tensor(key) for key in archive.keys() if 'lora_B' in key]
        assert weights and all(weight.isfinite().all().item() for weight in weights)
        nonzero = sum(bool(weight.count_nonzero().item()) for weight in weights)
        assert nonzero > 0
        print(f'THINK_CHECKPOINT_PASS nonzero={nonzero}/{len(weights)} eval_loss={evaluation[-1]}')


if __name__ == '__main__':
    main()
