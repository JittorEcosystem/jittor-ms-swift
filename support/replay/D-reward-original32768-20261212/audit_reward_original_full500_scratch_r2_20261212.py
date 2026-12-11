"""Independent completion audit; consumes existing GPU evidence only."""
import argparse
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import tarfile

p = argparse.ArgumentParser()
p.add_argument('--root', type=pathlib.Path, required=True)
p.add_argument('--job', required=True)
p.add_argument('--output', type=pathlib.Path)
a = p.parse_args()
assert a.job.isdigit()
sys.path.insert(0, str(a.root))
import evaluate_l2_score_artifacts as metrics

def load(path):
    return json.loads(path.read_text())

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

export = a.root / ('candidate-sdpa-full-' + a.job)
score = a.root / ('original32768-candidate500-' + a.job)
verification = load(export / 'candidate-original32768-export-verification.json')
assert verification['step'] == a.job + '.0'
assert verification['status'] == 'candidate_original32768_export_verified_only_frozen500_pending'
assert verification['safetensors_keys'] == 531
assert verification['quantized_group_counts'] == dict(qweight=120, qzeros=120, scales=120, g_idx=120)
preflight = load(export / 'gpu-preflight.json')
assert preflight['step'] == a.job + '.0' and preflight['actual_gpus'] == 1
assert '4090' in preflight['name'] and preflight['free_MiB'] >= preflight['required_free_MiB'] == 18432
gate = load(export / 'silu-gate/gate-report.json')
assert gate['passed'] and not gate['failures'] and gate['fallback'] == 0
assert len(gate['records']) == 57 and all(v['passed'] for v in gate['records'])
assert set(verification['observer']['gpu_scorer_process_tree_peak_sampled_mib_by_uuid']) == {preflight['uuid']}
provenance = load(score / 'jittor.jsonl.provenance.json')
gpu = load(score / 'jittor.jsonl.gpu-observation.json')
observer = load(score / 'process-tree-observer.json')
assert provenance['slurm_job_id'] == gpu['job'] == a.job
assert provenance['slurm_step_id'] == gpu['step'] == '1'
assert provenance['pairs'] == 500 and '4090' in provenance['gpu_name']
assert provenance['torch'].startswith('2.11.0')
assert gpu['completed'] and gpu['calls'] == 1000
assert gpu['logits_devices'] == ['cuda:0'] and gpu['parameters'] == {'cuda:0': 51}
assert observer['slurm_step_id'] == a.job + '.1' and observer['scorer_exit_code'] == 0
assert set(observer['gpu_scorer_process_tree_peak_sampled_mib_by_uuid']) == {preflight['uuid']}
model = pathlib.Path(verification['artifact_dir'])
archive = load(export/'scratch-collector-verified.json')
assert archive['verified'] and archive['all_members_sha256_verified'] and archive['job']==a.job
def artifact_digest(name):
    if (model/name).is_file(): return digest(model/name)
    with tarfile.open(archive['archive'],'r:') as stream:
        h=hashlib.sha256()
        with stream.extractfile(name) as member:
            for block in iter(lambda:member.read(8<<20),b''):h.update(block)
        return h.hexdigest()
frame=load(export/'original-calibration-frame.json')
assert frame['original_provider_unchanged'] and frame['frozen_original_match']
assert frame['shape']==[1,32768]
native_trace=load(a.root.parent/'reward-approved-math-20261210/first-wo-attn-r3-256668/native/frozen-first-wo/report.json')
assert frame['values_sha256']==native_trace['tensors']['token_ids']['values_sha256']
component=load(export/'private-components/report.json')
assert component['passed'] and component['actual_gpus']==1 and component['fallback']==0
assert all(v['bitwise_equal'] for v in component['records'].values())
math_state=load(export/'private-math-original-export.json')
assert math_state['pytest_exit']==0 and math_state['fallback']==0
assert math_state['stats']['cpu_pow_vector_width'] in [8,16]
assert math_state['stats']['cpu_pow_calls']>=24 and math_state['stats']['efficient_attention_calls']==144
assert math_state['sleef_library_sha256']=='88e4e34e938e5bfccbabec460cfdbef8c283cbeb4a58476267d0f89b0cb888d0'
assert math_state['efficient_library_sha256']=='5c0439499f3e02dd76fdb2ca4b4b1672589436df2873140364c55f7f1bf0c8db'
assert pathlib.Path(provenance['model_dir']).resolve() == model.resolve()
assert artifact_digest('config.json') == provenance['config_sha256'] == verification['files']['config.json']['sha256']
assert artifact_digest('model.safetensors') == provenance['weight_files']['model.safetensors']['sha256'] == verification['files']['model.safetensors']['sha256']
assert digest(score / 'jittor.jsonl') == provenance['raw_scores_sha256']
frozen = metrics.read_frozen(a.root / 'holdout-hh-rlhf-09be8c5/reward-500-encoded-inputs.jsonl')
paths = dict(reference=a.root / 'l2-scores-241066/reference.jsonl', native=a.root / 'original32768-native500-251948/native.jsonl', jittor=score / 'jittor.jsonl')
raw = {k: metrics.read_scores(v, frozen) for k, v in paths.items()}
computed = metrics.evaluate(**raw)
saved = load(score / 'frozen500-original32768-comparison.json')
for key, value in computed.items():
    assert saved[key] == value, key
assert saved['score_file_sha256'] == {k: digest(v) for k, v in paths.items()}
assert saved['input_sha256'] == provenance['frozen_input_sha256'] == metrics.FROZEN_INPUT_SHA256
states = subprocess.check_output(['sacct', '-j', a.job, '--format=JobIDRaw,State,ExitCode,AllocTRES', '-n', '-P'], text=True)
for step in [a.job + '.0', a.job + '.1']:
    rows = [s.split('|') for s in states.splitlines() if s.startswith(step + '|')]
    assert len(rows) == 1 and rows[0][1:3] == ['COMPLETED', '0:0'] and 'gres/gpu=1' in rows[0][3], states
report = dict(scratch_archive=archive,private_components=component,private_math=math_state,reused_SiLU_gate_step='256109.0',audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), node_id='tests/export/test_quant.py::test_reward_model', export_step=a.job+'.0', score_step=a.job+'.1', actual_gpus=1, gpu=provenance['gpu_name'], gpu_uuid=preflight['uuid'], gpu_preflight=preflight, SiLU_gate_cases=57, SiLU_gate_pass=True, status='passed_original32768_and_frozen500' if computed['frozen_metric_budget_met'] else 'valid_original500_failure_not_pass', official_full_L2_credit=computed['frozen_metric_budget_met'], metrics=saved, provenance=provenance, gpu_observation=gpu, model_export_verification=verification, source_rows_and_input_ids_match=True, all_scores_finite=True, scope='Original32768/256 export and unchanged frozen500; no CPU-only or L4 credit')
out = a.output or score / 'root-independent-provenance-audit.json'
assert not out.exists(), out
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(dict(status=report['status'], metrics=saved), indent=2))
