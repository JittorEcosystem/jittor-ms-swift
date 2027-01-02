"""Host-only negative controls. Synthetic evidence never grants device support."""
import ast
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
import upstream_inventory as upstream
import feature_inventory
import runtime_context
import run_upstream_tests
import support_matrix
import check_support
import benchmark
import jittor_ms_swift
from _installation_receipts import host_installation_receipt
ROOT=Path(__file__).resolve().parents[1]

def inputs():return upstream.catalog(),json.loads((upstream.SNAPSHOT/'source-tree.json').read_text())

def test_pinned_official_inputs_and_catalog():
    assert upstream.catalog()==json.loads((ROOT/'support/upstream-catalog.json').read_text())
    axes={axis['axis']:axis['count'] for axis in upstream.catalog()['axes']}
    assert axes['model_family']>0 and all(value>0 for value in axes.values())

def test_import_is_inert_and_no_patch_entrypoint():
    command="import sys,jittor_ms_swift; assert not {'torch','swift','jittor'} & set(sys.modules)"
    subprocess.run([sys.executable,'-c',command],env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1'),check=True)
    assert not hasattr(jittor_ms_swift,'register')

def test_version_recipe_rejects_wrong_dependency(monkeypatch):
    monkeypatch.setattr(jittor_ms_swift,'version',lambda name:'wrong')
    with pytest.raises(RuntimeError):jittor_ms_swift.check_versions()

@pytest.mark.parametrize('mutation',['change','add','delete','symlink'])
def test_snapshot_rejects_any_source_change(tmp_path,mutation):
    path=tmp_path/'module.py';path.write_text('pass\n');lock={'files_sha256':upstream.inventory(tmp_path)}
    if mutation=='change':path.write_text('raise RuntimeError\n')
    elif mutation=='add':(tmp_path/'extra.bin').write_bytes(b'payload')
    elif mutation=='delete':path.unlink()
    else:(tmp_path/'link').symlink_to(path)
    with pytest.raises(ValueError):upstream.check(tmp_path,lock)

@pytest.mark.parametrize('mutation',['change','add','delete','symlink'])
def test_installed_source_inventory_is_exact(tmp_path,monkeypatch,mutation):
    path=tmp_path/'__init__.py';path.write_text('pass\n');expected=upstream.inventory(tmp_path)
    monkeypatch.setattr(upstream,'expected_payload',lambda:expected)
    if mutation=='change':path.write_text('different')
    elif mutation=='add':(tmp_path/'extra.dat').write_bytes(b'extra')
    elif mutation=='delete':path.unlink()
    else:(tmp_path/'link').symlink_to(path)
    with pytest.raises(ValueError):upstream.verify_installed(tmp_path)

def test_only_source_bound_generated_bytecode_is_ignored(tmp_path,monkeypatch):
    (tmp_path/'__init__.py').write_text('pass\n');expected=upstream.inventory(tmp_path)
    monkeypatch.setattr(upstream,'expected_payload',lambda:expected)
    (tmp_path/'__pycache__').mkdir();(tmp_path/'__pycache__/__init__.cpython-311.pyc').write_bytes(b'cache')
    assert upstream.verify_installed(tmp_path)==expected
    (tmp_path/'__pycache__/unowned.cpython-311.pyc').write_bytes(b'unowned')
    with pytest.raises(ValueError):upstream.verify_installed(tmp_path)

@pytest.mark.parametrize('backend',['torch','jittor'])
def test_wrong_backend_rejected(backend):
    class Var:pass
    class Native(Var):pass
    foreign=type('Tensor',(),{'__module__':'torch'})
    with pytest.raises(RuntimeError):runtime_context.verify_backend(SimpleNamespace(Tensor=Native if backend=='torch' else foreign),backend,SimpleNamespace(Var=Var))

def test_native_oracle_rejects_shim_context():
    torch=SimpleNamespace(Tensor=type('Tensor',(),{'__module__':'torch'}),_torch_compat_install_context=True)
    with pytest.raises(RuntimeError):runtime_context.verify_backend(torch,'torch')

def test_device_probe_rejects_fallback():
    with pytest.raises(RuntimeError):runtime_context.verify_device(SimpleNamespace(device='cpu',item=lambda:2.),'cuda')

@pytest.mark.parametrize('reports',[[],[dict(when='setup',outcome='passed')],[dict(when='call',outcome='skipped')],[dict(when='call',outcome='passed',wasxfail='expected')]])
def test_skip_only_or_xfail_is_not_pass(reports):assert not run_upstream_tests.has_real_pass(reports)

@pytest.mark.parametrize('node',['../tests/example.py',os.path.sep+'example.py','tests/../../example.py'])
def test_upstream_selection_rejects_escape(node):
    with pytest.raises(ValueError):run_upstream_tests.selection(None,[node])

def test_official_runner_uses_external_test_only_tree(monkeypatch,tmp_path):
    target=tmp_path/'run.json';seen={}
    def fake_run(command,cwd,env,timeout):
        root=Path(cwd);seen['called']=True
        assert (root/'tests').is_dir() and not (root/'swift').exists() and not (root/'source').exists()
        assert str(upstream.SNAPSHOT) not in env['PYTHONPATH']
        assert env['PYTEST_DISABLE_PLUGIN_AUTOLOAD']=='1' and 'PYTEST_ADDOPTS' not in env and 'PYTEST_PLUGINS' not in env
        receipt=host_installation_receipt(tmp_path)
        Path(json.loads(command[-1])[2]).write_text(json.dumps(dict(receipt,kind='official-tests',exit_code=0)),encoding='utf-8')
        return {'returncode':0, 'worker_process_exit_code':0, 'error':None,
                'error_type':None, 'process_control':{'closed':True}}
    monkeypatch.setattr(run_upstream_tests, 'run_worker', fake_run)
    monkeypatch.setenv('PYTEST_ADDOPTS', '-k skip')
    monkeypatch.setenv('PYTEST_PLUGINS', 'foreign_plugin')
    monkeypatch.setattr(sys,'argv',['runner','--backend','torch','--suite','sampler-contracts','--output',str(target)])
    assert run_upstream_tests.main()==0 and seen['called']

def test_registry_feature_sources_are_complete():
    catalog,paths=inputs();rows=feature_inventory.discover(catalog,paths)
    assert len({row['id'] for row in rows})==len(rows)
    assert all(row['sources'] and set(row['sources'])<=set(paths) for row in rows)
    assert {row['group'] for row in rows}=={'tests','examples','example_tasks'}
    assert any(row['sources']==['swift/cli/sft.py'] for row in rows)
    assert not any(row['sources']==['swift/cli/utils.py'] for row in rows)

def test_new_test_starts_unverified():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths)
    changed=copy.deepcopy(catalog);extra='tests/test_future.py';changed['official_test_files'].append(extra)
    refreshed=support_matrix.refresh_features(scope,changed,paths+[extra])
    new=[row for row in refreshed['upstream_features'] if row['id'] not in {old['id'] for old in scope['upstream_features']}]
    assert len(new)==1 and set(new[0]['backends'].values())=={'unverified'}

def test_documents_configs_and_helpers_do_not_become_support_rows():
    catalog,paths=inputs()
    extra=['docs/source/Instruction/Future.md','examples/config.yaml','swift/cli/utils.py']
    rows=feature_inventory.discover(catalog,paths+extra)
    assert not any(path in row['sources'] for path in extra for row in rows)

def test_removal_requires_review():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths);scope['upstream_features'].append({'id':'removed'})
    with pytest.raises(ValueError,match='disappeared'):support_matrix.refresh_features(scope,catalog,paths)

def test_accepted_source_changes_require_review():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths)
    scope['upstream_features'][0]['backends']['cpu']='supported';scope['upstream_features'][0]['sources']=['changed']
    with pytest.raises(ValueError,match='provenance changed'):support_matrix.refresh_features(scope,catalog,paths)

def test_host_evidence_cannot_promote_feature():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths);scope['upstream_features'][0]['backends']['cuda']='supported'
    with pytest.raises(ValueError,match='Host evidence'):support_matrix.validate(scope,{'runtime_runs':{}},{})

@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1,True,False,None])
def test_invalid_tolerances_rejected(value):assert not support_matrix.valid_tolerance(value)

def test_parent_device_probe_cannot_grant_node_support():
    with pytest.raises(ValueError,match='per-node'):support_matrix.validate_placement({'probe_device':'cuda'},['tests/x.py::test'],'cuda')

@pytest.mark.parametrize('mutation',['device','count','hash','worker'])
def test_invalid_per_node_placement_rejected(mutation):
    evidence={'device':'cuda','tensors_observed':1,'trace_sha256':'a'*64,'worker_scope':'single_process'}
    if mutation=='device':evidence['device']='cpu'
    elif mutation=='count':evidence['tensors_observed']=True
    elif mutation=='hash':evidence['trace_sha256']='missing'
    else:evidence['worker_scope']='unknown workers'
    with pytest.raises(ValueError):support_matrix.validate_placement({'node_placement':{'node':evidence}},['node'],'cuda')

@pytest.mark.parametrize('value',['0','-1'])
def test_benchmark_invalid_counts(value):
    with pytest.raises(argparse.ArgumentTypeError):benchmark.positive(value)

def test_benchmark_full_state_rejects_missing_backbone(tmp_path):
    import numpy as np
    path=tmp_path/'state.npz';np.savez(path,lora_A=np.zeros((1,)))
    model=SimpleNamespace(named_parameters=lambda:[('backbone',SimpleNamespace(shape=(1,)))],named_buffers=lambda:[])
    with pytest.raises(ValueError,match='all parameters'):benchmark.transfer_state(model,None,path)


@pytest.mark.parametrize('entry', ['read', 'write'])
@pytest.mark.parametrize('collision', ['parameter', 'buffer', 'both'])
def test_state_names_cannot_hide_an_entry(tmp_path, entry, collision):
    # Identical objects still need unambiguous names in both directions.
    value = SimpleNamespace(device='cpu')
    item = ('same', value)
    parameters = {'parameter': [item, item], 'buffer': [], 'both': [item]}[collision]
    buffers = {'parameter': [], 'buffer': [item, item], 'both': [item]}[collision]
    model = SimpleNamespace(named_parameters=lambda: iter(parameters), named_buffers=lambda: iter(buffers))
    with pytest.raises(ValueError, match='Ambiguous state names'):
        if entry == 'read':
            benchmark.transfer_state(model, None, tmp_path / 'unopened.npz')
        else:
            benchmark.snapshot(model, None, None, 'cpu')


def test_snapshot_copies_distinct_names_even_when_they_share_one_value():
    import numpy as np

    source = np.array([4.0], dtype=np.float32)
    value = SimpleNamespace(device='cpu', detach=lambda: value, cpu=lambda: value, numpy=lambda: source)
    model = SimpleNamespace(named_parameters=lambda: [('p', value)], named_buffers=lambda: [('b', value)])
    arrays = benchmark.snapshot(model, None, None, 'cpu')
    source[0] = 7.0
    assert list(arrays) == ['p', 'b']
    assert arrays['p'].tolist() == arrays['b'].tolist() == [4.0]
    assert not np.shares_memory(arrays['p'], arrays['b'])


def test_output_cannot_overwrite(tmp_path):
    path=tmp_path/'evidence.json';path.write_text('{}')
    with pytest.raises(ValueError):benchmark.external_new(path)

def test_support_source_and_generated_pages():
    results=json.loads((ROOT/'support/results.json').read_text())
    pending_path=ROOT/'support/source-qualification.json'
    if pending_path.is_file():
        result_bytes=(ROOT/'support/results.json').read_bytes()
        pending=json.loads(pending_path.read_text())
        assert pending['status']=='pending'
        assert check_support._pending_source(
            ROOT, results, result_bytes, check_support.runtime_inventory(ROOT,'jittor_ms_swift')) is not None
        assert pending['historical_runtime_source_sha256']==results['runtime_source_sha256']
        assert check_support.runtime_inventory(ROOT,'jittor_ms_swift')==pending['current_runtime_source_sha256']
    else:
        assert check_support.runtime_inventory(ROOT,'jittor_ms_swift') == results['runtime_source_sha256']
    scope=json.loads((ROOT/'support/scope.json').read_text())
    import public_support_report
    registry,titles,lock=public_support_report.inputs()
    for english in (False,True):
        expected=public_support_report.support(registry,titles,lock,english)
        assert expected==(ROOT/'docs'/('support.en.md' if english else 'support.md')).read_text()
        next(row for row in scope['upstream_features'] if row['group']=='example_tasks')['limitations']='Only measured configuration.'
        assert 'Only measured configuration.' in support_matrix.render_validation(scope,results,english)
        next(row for row in scope['upstream_features'] if row['group']=='example_tasks').pop('limitations')
    assert public_support_report.render(False)==1+len(titles)

def test_package_scripts_relocate(tmp_path):
    clone=tmp_path/'arbitrary-name';clone.mkdir()
    for directory in ('tools','upstream','support','docs','jittor_ms_swift'):shutil.copytree(ROOT/directory,clone/directory,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'compatibility.json',clone/'compatibility.json')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    for script,args in [('upstream_inventory.py',[]),('benchmark.py',['--help']),('run_upstream_tests.py',['--help'])]:
        result=subprocess.run([sys.executable,str(clone/'tools'/script)]+args,env=env,capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def test_compare_rejects_invalid_timing():
    from compare_benchmarks import compare
    fields = ('kind','task','seed','batch','max_length','device','platform_family','hardware','recipe_versions','upstream_commit','upstream_source_sha256','model_files_sha256','dataset_sha256','initial_parameter_hashes')
    oracle = dict.fromkeys(fields, 'same')
    oracle.update(backend='torch',warmup=1,iterations=1,seconds=[1.0],median_seconds=1.0,optimizer_steps=[1,2],updated_parameters=['weight'],upstream_source_after_sha256='same')
    candidate = dict(oracle,backend='jittor',fallback_before=0,fallback_after=0)
    assert compare(oracle,candidate)['jittor_over_torch'] == 1
    for value in (0, -1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError):compare(oracle,dict(candidate,seconds=[value],median_seconds=value))
    with pytest.raises(ValueError):compare(oracle,dict(candidate,optimizer_steps=[1]))
    with pytest.raises(ValueError):compare(oracle,dict(candidate,upstream_source_after_sha256='changed'))


def test_test_summary_requires_every_target_not_one_pass():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths)
    results=json.loads((ROOT/'support/results.json').read_text())
    rows=[row for row in scope['upstream_features'] if row['group']=='tests']
    text='\n'.join(support_matrix.feature_sections(scope,results,True))
    assert '| [Unit tests](testing.en.md) | Unverified' in text
    assert not any('](' in line and '/tests/' in line for line in text.splitlines())
    rows[0]['backends']['cpu']='supported'
    assert '| [Unit tests](testing.en.md) | Partial' in '\n'.join(support_matrix.feature_sections(scope,results,True))
    for row in rows:row['backends']['cpu']='supported'
    assert '| [Unit tests](testing.en.md) | Partial' in '\n'.join(support_matrix.feature_sections(scope,results,True))


def test_public_cli_tasks_remain_independent():
    catalog,paths=inputs();scope=support_matrix.refresh_features({'cases':[]},catalog,paths)
    results=json.loads((ROOT/'support/results.json').read_text())
    text='\n'.join(support_matrix.feature_sections(scope,results,True))
    assert '[swift sft](' in text and '[swift rlhf](' in text
    assert '[swift/cli/sft.py](' not in text
