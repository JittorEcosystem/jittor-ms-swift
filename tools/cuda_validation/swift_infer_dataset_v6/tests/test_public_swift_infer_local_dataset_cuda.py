"""Adapted public swift infer dataset path, with the original request semantics."""
import json
import os
import subprocess
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ['SWIFT_DATASET_STATE_ROOT']).resolve()
MODEL = Path(os.environ['SWIFT_DATASET_MODEL']).resolve()
GUARD = TASK / 'guard'
SWIFT = Path(os.environ['SWIFT_DATASET_SWIFT_BIN']).resolve()
PROMPTS = ['Write a greeting in one short sentence.', 'Give a brief farewell in one sentence.']


def test_public_swift_infer_stream_two_local_dataset_rows_cuda():
    run = Path(os.environ['SWIFT_INFER_DATASET_RUN_DIR'])
    result_path = run / 'infer-result.jsonl'
    runtime_path = run / 'cli-runtime.json'
    argv = [
        str(SWIFT), 'infer', '--model', str(MODEL), '--model_type', 'qwen2',
        '--template', 'qwen2_5', '--infer_backend', 'transformers',
        '--device_map', 'cuda:0', '--torch_dtype', 'float32', '--attn_impl', 'eager',
        '--val_dataset', str(TASK / 'fixture.jsonl'), '--stream', 'true',
        '--max_new_tokens', '16', '--temperature', '0', '--result_path', str(result_path),
        '--dataset_shuffle', 'false', '--val_dataset_shuffle', 'false',
    ]
    (run / 'cli-command.json').write_text(json.dumps(argv, indent=2) + '\n')
    env = os.environ.copy()
    env.update({
        'PYTHONPATH': str(GUARD) + os.pathsep + env.get('PYTHONPATH', ''),
        'SWIFT_INFER_CLI_GUARD': '1', 'SWIFT_INFER_CLI_RUNTIME_JSON': str(runtime_path),
        'SWIFT_INFER_CLI_RUN_DIR': str(run), 'JITTOR_TORCH_SKIP_EXT_BUILD': '1',
        'JITTOR_TORCH_SHIM': '1', 'JT_USE_CUDA': '1', 'CUDA_VISIBLE_DEVICES': '0',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'MODELSCOPE_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
        'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
    })
    proc = subprocess.run(argv, input='', text=True, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1150)
    (run / 'cli-stdout.log').write_text(proc.stdout)
    (run / 'cli-exit-code.txt').write_text(f'{proc.returncode}\n')
    assert proc.returncode == 0
    assert runtime_path.is_file(), 'public infer_main did not yield a CUDA runtime receipt'
    runtime = json.loads(runtime_path.read_text())
    assert runtime['status'] == 'passed' and runtime['entrypoint_hook'] == 'swift.pipelines.infer_main'
    assert runtime['result_count'] == 2
    assert runtime['model_path'] == str(MODEL)
    assert runtime['infer_backend'] == 'transformers'
    assert runtime['model_class'].endswith('.Qwen2ForCausalLM')
    assert runtime['model_parameter_count'] == 338
    assert runtime['parameter_devices'] == {'cuda:0': 338}
    assert runtime['fallback_delta'] == 0
    assert runtime['jittor_core_binary']['sha256'] == os.environ['SWIFT_DATASET_EXPECTED_CORE_SHA256']
    assert all(v for k, v in runtime['checks'].items() if k != 'source_commits')
    assert result_path.is_file(), 'public result_path JSONL missing'
    rows = [json.loads(line) for line in result_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 2
    for row, prompt in zip(rows, PROMPTS):
        assert isinstance(row['response'], str) and row['response'].strip()
        assert row['messages'][0] == {'role': 'user', 'content': prompt, 'loss': None, 'loss_scale': None}
        assert row['dataset'] == str(TASK / 'fixture.jsonl')
        assert row['messages'][-1] == {'role': 'assistant', 'content': row['response']}
        assert f'[QUERY] {prompt}' in proc.stdout
        assert row['response'] in proc.stdout
    trace = [json.loads(line) for line in (run / 'sitecustomize-process-trace.jsonl').read_text().splitlines() if line]
    children = [x for x in trace if x.get('phase') == 'sitecustomize-enter'
                and x.get('argv') and x['argv'][0].endswith('/swift/cli/infer.py')]
    assert children, 'official swift infer child did not load the runtime guard'
    assert runtime['entrypoint_pid'] in {x['pid'] for x in children}
    (run / 'strict-result.json').write_text(json.dumps({
        'status': 'passed', 'nodeid': __name__ + '::test_public_swift_infer_stream_two_local_dataset_rows_cuda',
        'rows': 2, 'prompts': PROMPTS, 'runtime': runtime,
    }, ensure_ascii=False, indent=2) + '\n')
