"""Host-only contracts for offline official model snapshots in original ID paths."""
import hashlib
import json
import os
from pathlib import Path

import pytest

import asset_access as access


def sealed_fixture(tmp_path, *, hardlink=False):
    cache = tmp_path/'model-cache'
    cache.mkdir()
    source_files = {'config.json':b'{"model_type":"fixture"}\n', 'pytorch_model.bin':b'official fixture bytes'}
    facts = {}
    for name, payload in source_files.items():
        (cache/name).write_bytes(payload)
        facts[name] = {'bytes':len(payload), 'sha256':hashlib.sha256(payload).hexdigest()}
    receipt = tmp_path/'official-modelscope-receipt.json'
    receipt.write_text(json.dumps({
        'model':'damo/tiny-fixture', 'requested_revision':'master',
        'source':'ModelScope official snapshot_download; host fixture',
        'resolved_snapshot_path':str(cache.resolve()), 'files':facts,
    }), encoding='utf-8')
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    manifest = tmp_path/'sealed-model-inputs.json'
    manifest.write_text(json.dumps({
        'schema_version':1, 'cache_roots':[str(cache)],
        'immutable_files':[{'root':0,'path':name,**identity} for name,identity in sorted(facts.items())],
        'input_receipts':[{'kind':'model-snapshot-v1','model':'damo/tiny-fixture',
            'requested_revision':'master','receipt_path':str(receipt),'receipt_sha256':receipt_sha,
            'root':0,'snapshot_relative_path':'.','file_count':len(facts)}],
    }), encoding='utf-8')
    work = tmp_path/'worker-cwd'
    for name,payload in source_files.items():
        target = work/'damo'/'tiny-fixture'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if hardlink:
            os.link(cache/name,target)
        else:
            target.write_bytes(payload)
    return manifest,cache,work


def historical_swift_fixture(tmp_path):
    """11-file, weight-free fixture shaped like the retained 7867 progress row."""
    model='Qwen/Qwen2.5-7B-Instruct'
    cache=tmp_path/'Qwen--Qwen2.5-7B-Instruct'/'snapshots'/'master'
    files={
        '.gitattributes':b'fixture attrs\n', 'LICENSE':b'fixture license\n',
        'README.md':b'fixture readme\n', 'config.json':b'{"model_type":"qwen2"}\n',
        'configuration.json':b'{}', 'generation_config.json':b'{}\n',
        'merges.txt':b'fixture merges\n', 'model.safetensors.index.json':b'{"weight_map":{}}\n',
        'tokenizer.json':b'{"version":"1.0"}\n', 'tokenizer_config.json':b'{}\n',
        'vocab.json':b'{"fixture":0}\n',
    }
    facts={}
    for name,payload in files.items():
        target=cache/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(payload)
        facts[name]={'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
    progress=tmp_path/'7867-progress.json'
    row={'model':model,'download_model':False,'requested_revision':None,
         'source':'2b11b79cf479de83335845b6d8cbc58125f8c21e',
         'sdk_api':'Unchanged swift.utils.safe_snapshot_download(model,download_model=False)',
         'started_at':'2026-11-10T05:50:14.417824+00:00',
         'candidate_device_support':False,'status':'downloaded',
         'snapshot_path':str(cache.resolve()),'files':facts,
         'finished_at':'2026-11-10T05:50:24.260949+00:00'}
    progress.write_text(json.dumps({'models':[row],'device_support_granted':False},sort_keys=True),encoding='utf-8')
    receipt_sha=hashlib.sha256(progress.read_bytes()).hexdigest()
    manifest=tmp_path/'swift-safe-sealed-inputs.json'
    manifest.write_text(json.dumps({
        'schema_version':1,'cache_roots':[str(cache.resolve())],
        'immutable_files':[{'root':0,'path':name,**identity} for name,identity in sorted(facts.items())],
        'input_receipts':[{'kind':'swift-safe-snapshot-v1','model':model,
            'receipt_path':str(progress.resolve()),'receipt_sha256':receipt_sha,
            'root':0,'snapshot_relative_path':'.','file_count':len(facts)}],
    },sort_keys=True),encoding='utf-8')
    work=tmp_path/'worker-cwd'
    for name,payload in files.items():
        target=work/model/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(payload)
    return manifest,progress,cache,work


def test_full_official_model_receipt_binds_offline_original_id_copy(tmp_path):
    manifest,cache,work = sealed_fixture(tmp_path)
    snapshot = access.snapshot(manifest)
    assert snapshot['verified'] is True
    assert snapshot['model_snapshots'][0]['model']=='damo/tiny-fixture'
    assert snapshot['model_snapshots'][0]['snapshot_path']==str(cache.resolve())
    inputs = access.model_working_directory_inventory(work,snapshot)
    assert set(inputs['files'])=={'damo/tiny-fixture/config.json','damo/tiny-fixture/pytorch_model.bin'}
    policy = access.policy(False,sealed_input_manifest=manifest,
                           environ=access.offline_environment(False))
    assert access.valid_policy(policy)
    assert policy['allow_network_assets'] is False
    assert set(policy['offline_flags'].values())=={'1'}
    assert policy['sealed_input_manifest_path']==str(manifest.resolve())


def test_model_inputs_survive_actual_neft_test_materialization(tmp_path):
    from test_materializer import materialize_tests, verify_materialized_assets

    manifest,_,work = sealed_fixture(tmp_path)
    sealed = access.snapshot(manifest)
    inputs = access.model_working_directory_inventory(work,sealed)
    nodes = ['tests/tuners/test_neft.py']
    original = materialize_tests(work,nodes,existing_inputs=inputs['files'])
    assert access.model_working_directory_inventory(work,sealed,expected=inputs)==inputs
    assert verify_materialized_assets(work,nodes,expected=original)==original
    (work/'damo'/'tiny-fixture'/'config.json').write_bytes(b'changed after materialization')
    with pytest.raises(ValueError,match='working-directory bytes differ'):
        access.model_working_directory_inventory(work,sealed,expected=inputs)


def test_original_receipt_or_snapshot_file_mismatch_is_rejected(tmp_path):
    manifest,cache,_ = sealed_fixture(tmp_path)
    before = access.snapshot(manifest)
    assert before['verified'] is True
    (cache/'pytorch_model.bin').write_bytes(b'changed')
    after = access.snapshot(manifest,before)
    assert after['verified'] is False
    assert after['changes']['modified']==['0/pytorch_model.bin']


def test_staged_model_copy_must_not_be_a_hardlink(tmp_path):
    try:
        manifest,_,work = sealed_fixture(tmp_path,hardlink=True)
    except OSError as error:
        pytest.skip('Hard links are unavailable in this host filesystem: '+str(error))
    snapshot = access.snapshot(manifest)
    assert snapshot['verified'] is True
    with pytest.raises(ValueError,match='independent regular copy'):
        access.model_working_directory_inventory(work,snapshot)


def test_sealed_inputs_cannot_enable_or_mix_network_assets(tmp_path):
    manifest,_,_ = sealed_fixture(tmp_path)
    with pytest.raises(ValueError,match='offline mode'):
        access.policy(True,manifest,environ=access.offline_environment(True),sealed_input_manifest=manifest)


def test_staged_literal_id_subtree_rejects_unreceipted_files(tmp_path):
    manifest,_,work = sealed_fixture(tmp_path)
    (work/'damo'/'tiny-fixture'/'extra.bin').write_bytes(b'unbound')
    snapshot = access.snapshot(manifest)
    assert snapshot['verified'] is True
    with pytest.raises(ValueError,match='outside receipt-bound'):
        access.model_working_directory_inventory(work,snapshot)


def test_historical_swift_receipt_binds_exact_weight_free_11_file_copy(tmp_path):
    manifest,progress,cache,work=historical_swift_fixture(tmp_path)
    snapshot=access.snapshot(manifest)
    assert snapshot['verified'] is True
    receipt=snapshot['model_snapshots'][0]
    assert receipt['kind']=='swift-safe-snapshot-v1'
    assert receipt['source_commit']=='2b11b79cf479de83335845b6d8cbc58125f8c21e'
    assert receipt['sdk_api']=='Unchanged swift.utils.safe_snapshot_download(model,download_model=False)'
    assert receipt['file_count']==11
    inputs=access.model_working_directory_inventory(work,snapshot)
    assert inputs['models']==['Qwen/Qwen2.5-7B-Instruct']
    assert len(inputs['files'])==11
    assert all(not name.lower().endswith(('.bin','.safetensors','.pt','.pth','.ckpt','.onnx','.gguf'))
               for name in inputs['files'])
    assert access._json_file(progress)[0]==receipt['receipt_sha256']
    assert cache.is_dir()
    from test_materializer import materialize_tests, verify_materialized_assets
    original=materialize_tests(work,['tests/llm/test_template.py'],existing_inputs=inputs['files'])
    assert access.model_working_directory_inventory(work,snapshot,expected=inputs)==inputs
    assert verify_materialized_assets(work,['tests/llm/test_template.py'],expected=original)==original


def test_sealed_launcher_worker_and_official_audit_accept_canonical_unchanged_deltas(tmp_path):
    """Exercise the actual launcher/worker sealed-input record shape through the maintained auditor."""
    from check_unit_evidence import EvidenceAuditError, audit_run
    from test_unit_evidence import observe

    manifest,_,_,work=historical_swift_fixture(tmp_path)
    sealed_before=access.snapshot(manifest)
    assert sealed_before['verified'] is True
    empty={'added':[],'removed':[],'modified':[]}
    assert sealed_before['changes']==empty
    assert sealed_before['directory_alias_changes']==empty
    working=access.model_working_directory_inventory(work,sealed_before)
    sealed_after=access.snapshot(manifest,sealed_before)
    assert sealed_after['verified'] is True
    assert sealed_after['changes']==empty
    assert sealed_after['directory_alias_changes']==empty
    assert sealed_after['manifest_sha256']==sealed_before['manifest_sha256']

    policy=access.policy(False,sealed_input_manifest=manifest,
                         environ=access.offline_environment(False))
    placement,_,source=observe(tmp_path,'answer = 42\nassert answer == 42',platform='cpu',candidate=False)
    nodeid='tests/test_observed.py::test_case'
    launcher_cwd=dict(working,before=working,after=working)
    worker_cwd=dict(working,before=working,after=working)
    run={'kind':'official-tests','backend':'torch','device':'cpu','pid':placement['pid'],
         'upstream_commit':'a'*40,'exit_code':0,'collected':[nodeid],'collection_errors':[],
         'reports':[{'nodeid':nodeid,**phase} for phase in placement['lifecycle']],
         'node_placement':{nodeid:placement},
         'asset_access_policy_before':policy,'asset_access_policy_after':policy,
         'launcher_asset_access_policy':policy,
         'launcher_sealed_inputs':{'before':sealed_before,'after':sealed_after},
         'sealed_inputs_before':sealed_before,'sealed_inputs_after':sealed_after,
         'launcher_working_directory':launcher_cwd,'working_directory':worker_cwd}
    expected={source.relative_to(tmp_path/'official').as_posix():hashlib.sha256(source.read_bytes()).hexdigest()}

    audited=audit_run(run,expected)
    assert audited['audit_status']=='integrity_verified'
    assert audited['input_working_directory']['file_count']==11
    assert audited['device_support_granted'] is False

    # The old missing/None baseline delta must still fail closed; only the
    # canonical empty before-and-after representation is accepted.
    broken=json.loads(json.dumps(run))
    broken['sealed_inputs_before']['changes']=None
    broken['launcher_sealed_inputs']['before']['changes']=None
    with pytest.raises(EvidenceAuditError,match='Sealed model cache changed during the official test'):
        audit_run(broken,expected)


def test_historical_swift_receipt_rejects_source_mutation_weights_and_mixed_categories(tmp_path):
    manifest,progress,_,_=historical_swift_fixture(tmp_path)
    data=json.loads(manifest.read_text(encoding='utf-8'))
    progress_data=json.loads(progress.read_text(encoding='utf-8'))
    progress_data['models'][0]['sdk_api']='invented downloader'
    progress.write_text(json.dumps(progress_data,sort_keys=True),encoding='utf-8')
    failed=access.snapshot(manifest)
    assert failed['verified'] is False
    assert 'Original Swift processor acquisition record changed' in failed['errors'][0]['error']

    manifest,progress,_,_=historical_swift_fixture(tmp_path/'weights-case')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    data['immutable_files'].append({'root':0,'path':'model.safetensors',
        'bytes':1,'sha256':hashlib.sha256(b'x').hexdigest()})
    data['input_receipts'][0]['file_count']+=1
    (Path(data['cache_roots'][0])/'model.safetensors').write_bytes(b'x')
    raw=json.loads(progress.read_text(encoding='utf-8'))
    raw['models'][0]['files']['model.safetensors']={'bytes':1,'sha256':hashlib.sha256(b'x').hexdigest()}
    progress.write_text(json.dumps(raw,sort_keys=True),encoding='utf-8')
    data['input_receipts'][0]['receipt_sha256']=hashlib.sha256(progress.read_bytes()).hexdigest()
    data['immutable_files'][-1]['sha256']=hashlib.sha256(b'x').hexdigest()
    manifest.write_text(json.dumps(data,sort_keys=True),encoding='utf-8')
    assert access.snapshot(manifest)['verified'] is False

    manifest,_,_,_=historical_swift_fixture(tmp_path/'mixed-case')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    data['input_receipts'].append({'kind':'dataset','path':str(tmp_path/'dataset.json'),
                                   'sha256':'0'*64,'dataset':'unrelated','rows':1,'content_sha256':'1'*64})
    manifest.write_text(json.dumps(data,sort_keys=True),encoding='utf-8')
    failed=access.snapshot(manifest)
    assert failed['verified'] is False
    assert 'cannot mix receipt categories' in failed['errors'][0]['error']
