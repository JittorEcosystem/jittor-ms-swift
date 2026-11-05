"""Run paired native/CUDA AdaLoRA Trainer traces sequentially on one GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name('adalora_training_probe.py')
SEEDS = (0, 7, 19)
ATOL = {'output': 2e-3, 'gradient': 1e-6, 'parameter': 2e-5}
RTOL = {'output': 1e-2, 'gradient': 2e-2, 'parameter': 1e-2}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def environment(state, runtime, seed):
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'JITTOR_TORCH_SHIM', 'JITTOR_TORCH_INDEPENDENT',
                'JITTOR_ECOSYSTEM_PACKAGE_SITE', 'JITTOR_CANDIDATE_PYTHON',
                'PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    home = state / 'workers' / f'{runtime}-seed{seed}'
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1',
        HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1', USE_TF='0', USE_FLAX='0', OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', JITTOR_ECOSYSTEM_TF32='0',
        HOME=str(home / 'home'), HF_HOME=str(home / 'huggingface'),
        XDG_CACHE_HOME=str(home / 'xdg'), TMPDIR=str(home / 'tmp'),
        JITTOR_HOME=str(home / 'jittor'), TORCH_HOME=str(home / 'torch'))
    for name in ('HOME', 'HF_HOME', 'XDG_CACHE_HOME', 'TMPDIR', 'JITTOR_HOME', 'TORCH_HOME'):
        Path(env[name]).mkdir(parents=True, exist_ok=True)
    return env


def fixed_dataset(path):
    rows = [
        {'messages': [{'role': 'user', 'content': 'What is 2 + 3? Answer with one number.'},
                      {'role': 'assistant', 'content': '5'}]},
        {'messages': [{'role': 'user', 'content': 'What is 4 + 1? Answer with one number.'},
                      {'role': 'assistant', 'content': '5'}]},
        {'messages': [{'role': 'user', 'content': 'What is 3 + 4? Answer with one number.'},
                      {'role': 'assistant', 'content': '7'}]},
        {'messages': [{'role': 'user', 'content': 'What is 6 - 2? Answer with one number.'},
                      {'role': 'assistant', 'content': '4'}]},
        {'messages': [{'role': 'user', 'content': 'What is 3 + 3? Answer with one number.'},
                      {'role': 'assistant', 'content': '6'}]},
        {'messages': [{'role': 'user', 'content': 'What is 8 - 3? Answer with one number.'},
                      {'role': 'assistant', 'content': '5'}]},
    ]
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def reuse_native_seed0(source, output, dataset, model_path):
    """Reuse a valid native trace, reconstructing only PEFT's pre-allocation mask."""
    source = source.resolve()
    source_npz = source / 'seed0-torch.npz'
    source_json = source / 'seed0-torch.json'
    source_dataset = source / 'fixed-train.jsonl'
    require(all(p.is_file() for p in (source_npz, source_json, source_dataset)),
            'Native seed-0 reuse source is incomplete')
    meta = json.loads(source_json.read_text())
    require(meta.get('runtime') == 'torch' and meta.get('device') == 'cuda' and meta.get('seed') == 0,
            'Reuse source is not the CUDA native seed-0 trace')
    require(meta.get('status') == 'failed'
            and meta.get('failures') == ['AdaLoRA rank_pattern is missing at step 0'],
            'Reuse source has failures beyond the audited missing initial rank mask')
    require(meta.get('steps') == {'forwards': 3, 'gradient_steps': 3, 'updates': 3},
            'Reuse source did not complete all three native updates')
    require(sha256(source_dataset) == sha256(dataset) == meta.get('dataset_sha256'),
            'Reused native trace used a different fixed dataset')
    require(Path(meta.get('model', '')).resolve() == model_path,
            'Reused native trace used a different model path')

    with np.load(source_npz, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    trainable = meta.get('identity', {}).get('trainable_parameters', [])
    rank_parameters = sorted(name for name in trainable if 'lora_E' in name)
    require(all(name.startswith('base_model.model.') for name in rank_parameters),
            'Native lora_E names do not have the expected PEFT wrapper prefix')
    rank_names = {name: name.removeprefix('base_model.model.') for name in rank_parameters}
    init_r = int(meta['configuration']['init_r'])
    require(len(rank_parameters) == len(trainable) // 3 and len(set(rank_names.values())) == len(rank_names),
            'Native AdaLoRA trainable scope is not complete A/E/B triplets')
    expected_rank_keys = {f'step/{step}/rank/{when}/{name}'
                          for step in range(3) for when in ('pre_update', 'post_update')
                          for name in rank_names.values()}
    present_rank_keys = {name for name in arrays if '/rank/' in name}
    initial_rank_keys = {f'step/0/rank/pre_update/{name}' for name in rank_names.values()}
    require(present_rank_keys == expected_rank_keys - initial_rank_keys,
            'Native trace has unexpected missing or extra AdaLoRA rank masks')
    for parameter_name, rank_name in rank_names.items():
        parameter = arrays.get('initial/parameter/' + parameter_name)
        require(parameter is not None and parameter.shape[0] == init_r,
                'Initial native lora_E tensor differs from configured init_r: ' + parameter_name)
        arrays[f'step/0/rank/pre_update/{rank_name}'] = np.ones((init_r,), dtype=np.bool_)

    cfg = meta['configuration']
    init_budget = len(rank_names) * init_r
    target_budget = len(rank_names) * int(cfg['target_r'])

    def budget(step):
        if step <= int(cfg['tinit']):
            return init_budget
        if step > int(cfg['total_steps']) - int(cfg['tfinal']):
            return target_budget
        ratio = 1 - (step - int(cfg['tinit'])) / (
            int(cfg['total_steps']) - int(cfg['tfinal']) - int(cfg['tinit']))
        return int((init_budget - target_budget) * ratio**3 + target_budget)

    rank_snapshots = (
        ('step/0/rank/pre_update', 0), ('step/0/rank/post_update', 1),
        ('step/1/rank/pre_update', 1), ('step/1/rank/post_update', 2),
        ('step/2/rank/pre_update', 2), ('step/2/rank/post_update', 3),
    )
    for prefix, allocation_step in rank_snapshots:
        total = sum(int(arrays[f'{prefix}/{name}'].sum()) for name in rank_names.values())
        require(total == budget(allocation_step),
                f'Native PEFT mask total differs from budget at allocation step {allocation_step}')
    for left, right in (('step/0/rank/post_update', 'step/1/rank/pre_update'),
                        ('step/1/rank/post_update', 'step/2/rank/pre_update'),
                        ('step/2/rank/pre_update', 'step/2/rank/post_update')):
        for name in rank_names.values():
            require(np.array_equal(arrays[f'{left}/{name}'], arrays[f'{right}/{name}']),
                    'Native rank mask changed without a PEFT allocator update: ' + name)

    for name, value in arrays.items():
        require(value.dtype.kind != 'f' or np.isfinite(value).all(),
                'Reused native trace contains non-finite values: ' + name)
    expected_measurements = {
        f'step/{step}/input/{key}' for step in range(3)
        for key in ('input_ids', 'attention_mask', 'labels')
    } | {f'step/{step}/output/{key}' for step in range(3) for key in ('loss', 'logits')}
    expected_measurements |= {f'step/{step}/gradient/{name}' for step in range(3)
                              for name in trainable if not meta['gradient_none_masks'].get(
                                  f'step/{step}/gradient/{name}', True)}
    expected_measurements |= {f'step/{step}/parameter/post_update/{name}' for step in range(3)
                              for name in trainable}
    expected_measurements |= {f'initial/parameter/{name}' for name in trainable}
    require(expected_measurements <= set(arrays), 'Native trace is missing required numerical tensors')

    with output.open('xb') as stream:
        np.savez(stream, **arrays)
    derived = dict(meta)
    derived.update(status='passed_reused_reference', failures=[], original_status=meta['status'],
        original_failures=meta['failures'], source_measurement_npz=str(source_npz),
        source_measurement_npz_sha256=sha256(source_npz),
        source_measurement_json_sha256=sha256(source_json),
        rank_initial_mask_reconstruction={
            'derived_fields': sorted(initial_rank_keys),
            'rule': 'PEFT RankAllocator.budget_schedule(0) == (init_bgt, False); before the first model.zero_grad allocation every configured rank is active.',
            'added_field_count': len(initial_rank_keys),
            'derived_npz_sha256': sha256(output),
        }, rank_allocation_observation=(
            'step-zero pre-update uses reconstructed PEFT init_bgt full-rank mask; '
            'all later masks are measured from the unchanged PEFT allocator.'))
    with output.with_suffix('.json').open('x', encoding='utf-8') as stream:
        json.dump(derived, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return {'runtime': 'torch', 'seed': 0, 'command': None, 'returncode': None,
        'log': str(source / 'seed0-torch.log'), 'npz': str(output),
        'metadata': str(output.with_suffix('.json')), 'reused_native_measurement': True,
        'original_worker_returncode': 1, 'source': str(source)}


def run_worker(python, runtime, seed, args, output, state, dataset, initial=None):
    command = [str(python), str(PROBE), '--root', str(ROOT), '--model', str(args.model),
        '--dataset', str(dataset), '--upstream', str(args.upstream), '--wheel', str(args.wheel),
        '--output', str(output), '--runtime', runtime, '--device', 'cuda', '--seed', str(seed)]
    if initial is not None:
        command += ['--initial-state', str(initial)]
    log = output.with_suffix('.log')
    with log.open('x', encoding='utf-8') as stream:
        result = subprocess.run(command, cwd=ROOT, env=environment(state, runtime, seed),
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    record = {'runtime': runtime, 'seed': seed, 'command': command,
              'returncode': result.returncode, 'log': str(log),
              'npz': str(output), 'metadata': str(output.with_suffix('.json'))}
    return record


def compare_pair(torch_npz, candidate_npz, torch_json, candidate_json):
    failures, metrics = [], {}
    ref_meta, cand_meta = json.load(torch_json.open()), json.load(candidate_json.open())
    for key in ('seed', 'model_files_sha256', 'dataset_sha256', 'upstream_source_sha256',
                'configuration'):
        if ref_meta.get(key) != cand_meta.get(key):
            failures.append('reference/candidate metadata mismatch: ' + key)
    ref_sources = ref_meta.get('measurement_source_sha256', {})
    cand_sources = cand_meta.get('measurement_source_sha256', {})
    observer_sources = {'tools/training/adalora_training_probe.py',
                        'tools/training/run_adalora_cuda.py'}
    if ref_meta.get('status') == 'passed_reused_reference':
        ref_comparable = {k: v for k, v in ref_sources.items() if k not in observer_sources}
        cand_comparable = {k: v for k, v in cand_sources.items() if k not in observer_sources}
        if set(ref_sources) != set(cand_sources) or ref_comparable != cand_comparable:
            failures.append('non-observer measurement sources differ from reused native trace')
    elif ref_sources != cand_sources:
        failures.append('reference/candidate metadata mismatch: measurement_source_sha256')
    for key in ('trainable_parameters', 'frozen_parameters'):
        if ref_meta['identity'].get(key) != cand_meta['identity'].get(key):
            failures.append('different AdaLoRA parameter scope: ' + key)
    for key in ('model_family', 'task', 'trainer', 'trainer_class',
                'trainer_registry_target', 'model_class', 'template_type'):
        if ref_meta['identity'].get(key) != cand_meta['identity'].get(key):
            failures.append('different Swift execution identity: ' + key)
    for key in ('version', 'wheel_sha256', 'payload_source_sha256', 'installed_files_sha256'):
        if ref_meta['swift_distribution'].get(key) != cand_meta['swift_distribution'].get(key):
            failures.append('actual installed Swift payload differs: ' + key)
    if ref_meta.get('status') not in ('passed', 'passed_reused_reference') \
            or cand_meta.get('status') != 'passed':
        failures.append('worker reported a failed measurement')
    if ref_meta.get('status') == 'passed_reused_reference' \
            and not ref_meta.get('source_measurement_npz'):
        failures.append('reused native trace lacks source provenance')
    if ref_meta.get('status') == 'passed_reused_reference' and ref_meta.get('seed') == 0 \
            and not ref_meta.get('rank_initial_mask_reconstruction'):
        failures.append('reused native seed 0 lacks rank-mask reconstruction provenance')
    if cand_meta.get('fallback_before') != 0 or cand_meta.get('fallback_after') != 0:
        failures.append('candidate did not prove zero backend fallback')
    if ref_meta.get('steps') != {'forwards': 3, 'gradient_steps': 3, 'updates': 3}:
        failures.append('native reference did not complete exactly three updates')
    if cand_meta.get('steps') != {'forwards': 3, 'gradient_steps': 3, 'updates': 3}:
        failures.append('candidate did not complete exactly three updates')
    if ref_meta.get('gradient_none_masks') != cand_meta.get('gradient_none_masks'):
        failures.append('None-gradient masks differ')

    with np.load(torch_npz, allow_pickle=False) as ref, np.load(candidate_npz, allow_pickle=False) as cand:
        if set(ref.files) != set(cand.files):
            failures.append('captured tensor field sets differ')
        for name in sorted(set(ref.files) & set(cand.files)):
            x, y = ref[name], cand[name]
            if x.shape != y.shape:
                failures.append(f'shape differs: {name}')
                continue
            if name.startswith('step/') and '/rank/' in name or name.startswith('step/') and '/input/' in name:
                if not np.array_equal(x, y):
                    failures.append(f'exact state differs: {name}')
                continue
            if name.startswith('initial/parameter/') and not np.array_equal(x, y):
                failures.append(f'initial adapter differs: {name}')
                continue
            category = 'gradient' if '/gradient/' in name else (
                'parameter' if '/parameter/post_update/' in name else 'output')
            diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
            max_abs = float(diff.max()) if diff.size else 0.
            close = np.allclose(x, y, atol=ATOL[category], rtol=RTOL[category], equal_nan=False)
            metrics[name] = {'shape': list(x.shape), 'max_abs': max_abs,
                'atol': ATOL[category], 'rtol': RTOL[category], 'passed': bool(close)}
            if not close:
                failures.append('numerical mismatch: ' + name)
    return {'seed': ref_meta['seed'], 'status': 'passed' if not failures else 'failed',
            'failures': failures, 'metrics': metrics, 'tolerances': {'atol': ATOL, 'rtol': RTOL},
            'reference_provenance': ref_meta.get('rank_initial_mask_reconstruction')}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--wheel', type=Path, required=True)
    p.add_argument('--oracle-python', type=Path, required=True)
    p.add_argument('--candidate-python', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reuse-native-seed0', type=Path,
                   help='Prior run directory containing an audited native seed-0 trace')
    args = p.parse_args(argv)
    args.root, args.model, args.upstream = (x.resolve() for x in (args.root, args.model, args.upstream))
    args.wheel, args.output = args.wheel.resolve(), args.output.resolve()
    if args.reuse_native_seed0 is not None:
        args.reuse_native_seed0 = args.reuse_native_seed0.resolve()
    require(args.root == ROOT, 'Runner root must be this AdaLoRA worktree')
    require(not args.root in args.output.parents and args.output != args.root,
            'State and evidence must be outside the source checkout')
    if args.reuse_native_seed0 is not None:
        require(args.reuse_native_seed0 != args.root and args.root not in args.reuse_native_seed0.parents,
                'Reused measurements must be outside the source checkout')
    require(args.model.is_dir() and args.upstream.is_dir() and args.wheel.is_file(),
            'Missing existing model, exact upstream checkout, or installed Swift wheel')
    require(not args.output.exists(), 'Output directory already exists')
    require(not git('status', '--porcelain').strip(), 'Commit the measurement source before running')
    baseline = git('rev-parse', 'HEAD')
    state = args.output
    state.mkdir(parents=True)
    dataset = state / 'fixed-train.jsonl'
    fixed_dataset(dataset)
    records = []
    references = {}
    if args.reuse_native_seed0 is not None:
        output = state / 'seed0-torch.npz'
        references[0] = output
        records.append(reuse_native_seed0(args.reuse_native_seed0, output, dataset, args.model))
    # Reuse the audited native seed-0 trace when requested, then run missing
    # native seeds. Candidate workers load each exact native AdaLoRA init.
    for seed in SEEDS:
        if seed in references:
            continue
        output = state / f'seed{seed}-torch.npz'
        record = run_worker(args.oracle_python, 'torch', seed, args, output, state, dataset)
        records.append(record)
        if record['returncode']:
            break
        if not output.is_file() or not output.with_suffix('.json').is_file():
            record['returncode'] = 1
            record['error'] = 'Native worker exited successfully without both evidence files'
            break
        references[seed] = output
    if len(references) == len(SEEDS):
        for seed in SEEDS:
            output = state / f'seed{seed}-jittor.npz'
            record = run_worker(args.candidate_python, 'jittor', seed, args, output, state,
                                dataset, initial=references[seed])
            records.append(record)
            if record['returncode']:
                break
    pairs = []
    for seed in SEEDS:
        ref_npz, cand_npz = state / f'seed{seed}-torch.npz', state / f'seed{seed}-jittor.npz'
        ref_json, cand_json = ref_npz.with_suffix('.json'), cand_npz.with_suffix('.json')
        if all(p.is_file() for p in (ref_npz, cand_npz, ref_json, cand_json)):
            pairs.append(compare_pair(ref_npz, cand_npz, ref_json, cand_json))
    failures = [f'seed {r["seed"]}: {e}' for r in pairs for e in r['failures']]
    failures += [f'{r["runtime"]} seed {r["seed"]}: worker exit {r["returncode"]}'
                 for r in records if r['returncode']]
    status = 'passed' if len(pairs) == 3 and not failures else 'failed'
    report = {'schema_version': 1, 'case': 'CUDA-13-AdaLoRA-Qwen2.5-1.5B',
        'status': status,
        'integration_commit': baseline, 'upstream_commit': 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2',
        'model': str(args.model), 'dataset': str(dataset), 'dataset_sha256': sha256(dataset),
        'reused_native_seed0': str(args.reuse_native_seed0) if args.reuse_native_seed0 else None,
        'seeds': list(SEEDS), 'sequential_records': records, 'paired_results': pairs,
        'failures': failures}
    with (state / 'comparison.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'output': str(state),
                      'pairs': len(pairs), 'failures': failures}, ensure_ascii=False), flush=True)
    require(report['status'] == 'passed',
            'AdaLoRA CUDA evidence failed; raw files were preserved at ' + str(state))


if __name__ == '__main__':
    main()
