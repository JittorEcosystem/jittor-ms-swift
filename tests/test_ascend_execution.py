"""Fail closed on incomplete Ascend evidence and pre-execution failures."""
from contextlib import contextmanager
import copy
import json
from types import SimpleNamespace

import pytest

import device_runtime
import run_upstream_tests
import runtime_context
import support_matrix


def ascend_placement(backend='jittor'):
    """Synthetic contract fixture only; it is never imported as device evidence."""
    return {'device':'ascend','tensors_observed':1,'trace_sha256':'a'*64,'worker_scope':'single_process',
            'placement_eligible':True,'device_pass_eligible':True,'lifecycle_complete':True,
            'host_only_or_no_qualifying_tensor':False,'observation_errors':[],
            'unexpected_accelerator_devices':[], 'qualifying_tensor_observations':1,
            'tensor_observations':3, 'trace_events':8,
            'pid':101,'threads':[202],'child_pids':[],'spawn_events':[],
            'thread_spawn_events':0,'configured_world_sizes':{'WORLD_SIZE':'1'},
            'observed_devices':{'cpu':2,'npu:0':1},
            'physical_locations':{'cpu':2,'device':1} if backend == 'jittor' else {'native_storage':3},
            'source_sha256':{'tests/test_case.py':'b'*64},
            'lifecycle':[{'when':phase,'outcome':'passed'} for phase in ('setup','call','teardown')]}


def validate_ascend(placement, backend='jittor'):
    support_matrix.validate_placement({'backend':backend,'node_placement':{'node':placement}},['node'],'ascend')


def test_platform_tensor_and_dispatch_names_are_distinct():
    assert device_runtime.platform_device('npu') == 'ascend'
    assert device_runtime.tensor_device('ascend') == 'npu'
    assert device_runtime.dispatch_backend('ascend') == 'acl'
    with pytest.raises(ValueError):
        device_runtime.tensor_device('made-up-accelerator')


@pytest.mark.parametrize('value', ['-1', str(2**32)])
def test_seed_rejects_interpreter_startup_failures(value):
    with pytest.raises(Exception, match='PYTHONHASHSEED'):
        run_upstream_tests.seed_value(value)


def test_source_failure_still_writes_a_new_external_failure_record(tmp_path, monkeypatch):
    def reject():
        raise ValueError('source guard failure')
    monkeypatch.setattr(run_upstream_tests, 'check', reject)
    target = tmp_path/'failure.json'
    with pytest.raises(ValueError, match='source guard'):
        run_upstream_tests.execute('torch', 'ascend', target, ['tests/missing.py'])
    record = json.loads(target.read_text(encoding='utf-8'))
    assert record['exit_code'] != 0 and record['error_type'] == 'ValueError'
    assert record['selected_file_count'] == 1
    assert record['file_collection']['tests/missing.py']['execution'] == 'not_executed'
    assert set(record['measurement_source_sha256']) == {
        'tools/upstream_launch.py','tools/upstream_receipts.py','tools/upstream_worker.py',
        'tools/run_upstream_tests.py','tools/runtime_context.py','tools/runtime_projection.py','tools/device_runtime.py',
        'tools/unit_evidence.py','tools/unit_recipe.py','tools/worker_process.py','tools/posix_worker.py',
        'tools/test_materializer.py','tools/asset_access.py','tools/asset_files.py','tools/asset_model_receipts.py',
        'tools/asset_policy.py','tools/asset_snapshot.py','tools/asset_verification.py',
        'tools/asset_working_directory.py','tools/evidence_io.py','tools/generated_outputs.py',
        'tools/processor_inputs.py','support/processor-input-profiles.json','tools/unit_profiles.py','support/unit-profiles.json','tools/argument_inputs.py','support/argument-input-profiles.json','upstream/test-assets.json','upstream/snapshot/LICENSE',
        'upstream/test-assets/examples/ray/gkd/rollout_colocate_teacher_colocate.yaml',
        'upstream/test-assets/examples/ray/gkd/rollout_colocate_teacher_standalone.yaml',
        'upstream/test-assets/examples/ray/gkd/rollout_separate_teacher_colocate.yaml'}


def test_exit_failure_keeps_the_updated_identity(tmp_path, monkeypatch):
    @contextmanager
    def runtime(*args):
        identity = {'fallback_before':0}
        yield SimpleNamespace(Tensor=type('Tensor',(),{})), None, identity
        identity['fallback_after'] = 9
        raise RuntimeError('exit guard failed')
    import pytest as pytest_module
    monkeypatch.setattr(runtime_context, 'runtime', runtime)
    monkeypatch.setattr(run_upstream_tests, 'check', lambda:{'commit':'a'*40,'version':'4.5.2'})
    monkeypatch.setattr(pytest_module, 'main', lambda *args,**kwargs:0)
    target = tmp_path/'failure.json'
    with pytest.raises(RuntimeError, match='exit guard'):
        run_upstream_tests.execute('torch','cpu',target,['tests/missing.py'],collect_only=True)
    record = json.loads(target.read_text(encoding='utf-8'))
    assert record['fallback_after'] == 9 and record['exit_code'] != 0
    assert record['kind'] == 'official-collection'


def test_ascend_allocation_rejects_duplicate_physical_ids(monkeypatch):
    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES', '0,0')
    with pytest.raises(RuntimeError, match='unique'):
        device_runtime.ascend_hardware(SimpleNamespace())


def test_python_file_cannot_impersonate_an_oracle_native_extension(tmp_path):
    path = tmp_path/'fake.py'
    path.write_text('pass\n')
    with pytest.raises(RuntimeError, match='native extension'):
        device_runtime.native_extension(path)


@pytest.mark.parametrize('field,value', [('placement_eligible',False),('device_pass_eligible',False),
    ('observation_errors',[{'error_type':'SourceChanged'}]),('host_only_or_no_qualifying_tensor',True),
    ('lifecycle_complete',False),('qualifying_tensor_observations',2)])
def test_ascend_gate_rejects_contradicted_positive_counts(field, value):
    record = ascend_placement()
    validate_ascend(record)
    changed = copy.deepcopy(record)
    changed[field] = value
    with pytest.raises(ValueError, match='Ascend per-node'):
        validate_ascend(changed)


@pytest.mark.parametrize('backend', ['jittor', 'torch'])
def test_ascend_gate_accepts_realistic_single_worker_counts_and_host_boundaries(backend):
    record = ascend_placement(backend)
    # No raw path exists in this fixture. CI checks the self-contained receipt.
    record['trace_path'] = '/unavailable-on-ci/raw-node.jsonl'
    validate_ascend(record, backend)
    record['configured_world_sizes'] = {}
    validate_ascend(record, backend)


@pytest.mark.parametrize('field,value', [
    ('pid', True), ('pid', 0), ('pid', -1), ('pid', '101'),
    ('threads', []), ('threads', [1, 2]), ('threads', [True]), ('threads', [0]), ('threads', ['202']),
    ('child_pids', [123]), ('child_pids', None), ('child_pids', ''),
    ('spawn_events', ['subprocess.Popen']), ('spawn_events', None), ('spawn_events', ''),
    ('thread_spawn_events', 1), ('thread_spawn_events', False), ('thread_spawn_events', -1),
    ('thread_spawn_events', 0.0), ('thread_spawn_events', '0'),
    ('configured_world_sizes', None), ('configured_world_sizes', {'WORLD_SIZE':'2'}),
    ('configured_world_sizes', {'WORLD_SIZE':True}), ('configured_world_sizes', {'WORLD_SIZE':1}),
    ('configured_world_sizes', {'WORLD_SIZE':'0'}), ('configured_world_sizes', {'WORLD_SIZE':'01'}),
    ('configured_world_sizes', {'UNKNOWN':'1'}),
])
def test_ascend_single_process_label_cannot_hide_workers_or_untyped_ids(field, value):
    record = ascend_placement()
    record[field] = value
    with pytest.raises(ValueError, match='Ascend per-node'):
        validate_ascend(record)


@pytest.mark.parametrize('field,value', [
    ('tensor_observations', True), ('tensor_observations', 0), ('tensor_observations', -1),
    ('tensor_observations', 1), ('tensor_observations', '3'),
    ('qualifying_tensor_observations', True), ('qualifying_tensor_observations', 0),
    ('qualifying_tensor_observations', -1), ('qualifying_tensor_observations', '1'),
    ('trace_events', True), ('trace_events', 0), ('trace_events', -1), ('trace_events', 7),
    ('observed_devices', {}), ('observed_devices', None),
    ('observed_devices', {'cpu':3}), ('observed_devices', {'npu:0':True,'cpu':2}),
    ('observed_devices', {'npu:0':0,'cpu':3}), ('observed_devices', {'npu:0':-1,'cpu':4}),
    ('observed_devices', {'npu:0':'1','cpu':2}), ('observed_devices', {'npu:0':1}),
    ('observed_devices', {'cuda:0':1,'cpu':2}), ('observed_devices', {'npu:-1':1,'cpu':2}),
    ('physical_locations', {}), ('physical_locations', None), ('physical_locations', {'cpu':3}),
    ('physical_locations', {'device':0,'cpu':3}), ('physical_locations', {'device':True,'cpu':2}),
    ('physical_locations', {'device':-1,'cpu':4}), ('physical_locations', {'device':'1','cpu':2}),
    ('physical_locations', {'device':1}), ('physical_locations', {'native_storage':3}),
])
def test_ascend_gate_rejects_count_device_and_physical_residency_contradictions(field, value):
    record = ascend_placement()
    record[field] = value
    with pytest.raises(ValueError, match='Ascend per-node'):
        validate_ascend(record)


def test_native_oracle_cannot_use_candidate_physical_location_receipts():
    record = ascend_placement('torch')
    record['physical_locations'] = {'device':3}
    with pytest.raises(ValueError, match='Ascend per-node'):
        validate_ascend(record, 'torch')


def test_ascend_gate_needs_the_actual_runtime_backend_to_interpret_physical_locations():
    record = ascend_placement()
    with pytest.raises(ValueError, match='Ascend per-node'):
        support_matrix.validate_placement({'node_placement':{'node':record}},['node'],'ascend')


def test_previous_cuda_trace_format_is_preserved():
    record = {'device':'cuda','tensors_observed':1,'trace_sha256':'a'*64,'worker_scope':'single_process'}
    support_matrix.validate_placement({'node_placement':{'node':record}},['node'],'cuda')


@pytest.mark.parametrize('backend', ['jittor', 'torch'])
def test_observer_receipt_and_ascend_gate_share_the_same_counter_contract(tmp_path, backend):
    # Exercise the observer using its explicitly synthetic host fixtures. This
    # verifies receipt plumbing and never establishes a real NPU result.
    from test_unit_evidence import observe
    record, _, _ = observe(tmp_path,
                           "host = FixtureTensor()\ndevice = FixtureTensor('npu:0', 'device', 'acl')\nassert host is not device",
                           platform='ascend', candidate=backend == 'jittor')
    validate_ascend(record, backend)
