"""Fixed reader template, bounded status aggregation and evidence visibility."""
import copy
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import validation_report as vr
import support_matrix as sm

def inputs():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    return sm.report_inputs(scope),results

def test_support_links_every_device_to_existing_stable_anchor():
    tasks,results=inputs()
    for english in (False,True):
        suffix='.en' if english else ''
        matrix=vr.support(tasks,results,english);ledger=vr.validation(tasks,results,english)
        assert '## ' not in matrix and '.json)' not in matrix
        for task in tasks:
            assert matrix.count('(validation'+suffix+'.md#'+vr.anchor(task['id'])+')')==3
            assert ledger.count('<a id="'+vr.anchor(task['id'])+'"></a>')==1
            assert task['title']['en' if english else 'zh'] in matrix
        assert [line for line in matrix.splitlines() if line.startswith('| [')][0].startswith('| ['+('Unit tests' if english else '单测')+']')

@pytest.mark.parametrize('change',['missing','extra','invalid','collision'])
def test_task_names_and_anchor_collisions_fail_closed(change):
    rows=[dict(id='a',group='example_tasks',task_path='examples/a-b',sources=['examples/a-b/run.py'])]
    names={'examples/a-b':{'zh':'测试任务','en':'Test task'}}
    if change=='missing':names={}
    if change=='extra':names['extra']={'zh':'多余','en':'Extra'}
    if change=='invalid':names['examples/a-b']['en']='bad|name'
    if change=='collision':
        rows.append(dict(id='b',group='example_tasks',task_path='examples/a_b',sources=['examples/a_b/run.py']))
        names['examples/a_b']={'zh':'另一个','en':'Another'}
    with pytest.raises(ValueError):vr.make_tasks({'upstream_features':rows},{'repository':'https://example.invalid','commit':'abc'},names)

def task_fixture():
    case=dict(id='selected',backends={d:{'status':'unverified'} for d in vr.DEVICES})
    return {'id':'task','title':{'zh':'任务','en':'Task'},'url':None,'cases':[case,copy.deepcopy(case)]}

def test_partial_negative_evidence_does_not_reject_whole_task_and_stays_visible():
    task=task_fixture();case=task['cases'][0]
    case['backends']['cpu']={'status':'unsupported','selection':{'reason':'selected configuration','command':'run selected'}}
    case['limitations']='unsupported dtype on selected model only'
    assert vr.status(task['cases'],'cpu')=='unverified'
    text=vr.validation([task],{},True)
    assert 'unsupported dtype on selected model only' in text and 'run selected' in text and 'Unsupported' in text

def test_failed_runs_and_plans_are_visible_without_becoming_passes():
    task=task_fixture();case=task['cases'][0]
    case['backends']['cpu'].update(run_id='failed-run',selection={'reason':'available hardware','command':'run selected'})
    results={'official_runs':{'failed-run':{'backend':'jittor','device':'cpu','exit_code':1,'error':'original failure'}}}
    text=vr.validation([task],results,True)
    assert 'Failed' in text and 'original failure' in text and 'available hardware' in text
    assert vr.status(task['cases'],'cpu')=='unverified'

def test_native_reference_cannot_become_candidate_and_all_bounded_is_still_partial():
    task=task_fixture()
    for case in task['cases']:case['backends']['cpu']={'status':'bounded_pass','run_id':'run'}
    assert vr.status(task['cases'],'cpu')=='partial'
    with pytest.raises(ValueError,match='candidate'):
        vr.support([task],{'official_runs':{'run':{'backend':'pytorch','device':'cpu','exit_code':0}}},True)

def test_not_applicable_needs_reason_and_unknown_status_is_rejected():
    task=task_fixture();task['cases'][0]['backends']['cpu']={'status':'not_applicable'}
    with pytest.raises(ValueError,match='reason'):vr.validation([task],{},True)
    task['cases'][0]['backends']['cpu']={'status':'invented'}
    with pytest.raises(ValueError,match='Unknown'):vr.support([task],{},True)


def test_existing_local_case_records_are_not_dropped():
    task=task_fixture();case=task['cases'][0]
    case['backends']['cpu']['selection']={'reason':'existing selected case'}
    tasks=vr.make_tasks({'upstream_features':[],'cases':[case]}, {'repository':'https://example.invalid','commit':'abc'}, {})
    assert 'existing selected case' in vr.validation(tasks,{},True)


def test_retained_configurations_preserve_versions_without_promoting_runtime_claims():
    tasks,results=inputs()
    retained=vr.recorded_configurations(results)
    assert len(retained)==52
    for key in ('examples/train/tuners/boft','examples/train/rlhf/opsd'):
        assert retained[key]['result']=='passed'
        assert retained[key]['device']=='cuda'
    assert retained['examples/train/early_stop']['configurations'][0]['global_step']==3
    assert retained['examples/train/cached_dataset']['configurations'][0]['sample_count']==4
    assert retained['examples/train/new_special_tokens']['configurations'][0]['new_token_id']==151745
    assert retained['examples/deploy/lora']['result']=='passed'
    assert retained['examples/deploy/lora']['device']=='cuda'
    for key in ('examples/infer/demo_reward_model.py','examples/deploy/reward_model'):
        record=retained[key]
        assert record['provenance']=='current_configuration'
        assert record['result']=='passed'
        assert record['device']=='cuda'
        assert 'Limited to' in record['limitations_en']
    dora=retained['examples/train/tuners/dora']
    assert [item['result_at_recorded_revision'] for item in dora['configurations']]==[
        'failed_default_dropout_parity','passed_bounded_deterministic_configuration']
    scope=json.loads((ROOT/'support/scope.json').read_text())
    assert all(row['backends']['cuda']=='unverified' for row in scope['upstream_features'])
    for english in (False,True):
        text=vr.support(tasks,results,english)
        assert ('Latest adapted regression failed; prior bounded test evidence retained' if english else '最新适配回归失败；既有有限测试证据保留') in text
        assert ('Latest adapted regression failed; prior bounded test evidence retained' if english else '最新适配回归失败；既有有限测试证据保留') in text
        ledger=vr.validation(tasks,results,english)
        assert '../support/accepted-configurations.json' in ledger
        assert '9.54e-7' in ledger


def test_retained_configurations_require_digest_and_do_not_bypass_candidate_gate():
    tasks,results=inputs()
    broken=copy.deepcopy(results)
    broken['recorded_configurations']['sha256']='0'*64
    with pytest.raises(ValueError,match='digest'):
        vr.support(tasks,broken,True)
    tasks=copy.deepcopy(tasks)
    task=next(t for t in tasks if t['id']=='examples/train/tuners/lora')
    task['cases'][0]['backends']['cuda']='supported'
    with pytest.raises(ValueError,match='candidate'):
        vr.support(tasks,results,True)


def test_acceptance_criteria_live_in_testing_not_execution_ledger():
    for suffix in ('','.en'):
        testing=(ROOT/'docs'/('testing'+suffix+'.md')).read_text()
        ledger=(ROOT/'docs'/('validation'+suffix+'.md')).read_text()
        assert '| L2' in testing and '| L2' not in ledger
        for phrase in ('不是新跑','These are recorded executions','not newly awarded'):
            assert phrase not in ledger


def test_directory_task_keeps_nested_scripts_and_chip_variants_together():
    sources=['examples/train/grpo/run.sh','examples/train/grpo/model/run.sh','examples/ascend/grpo/run.sh']
    row=dict(id='grpo',group='example_tasks',task_path='examples/train/grpo',
             description_zh='GRPO 强化学习',description_en='GRPO training',sources=sources)
    tasks=vr.make_tasks({'upstream_features':[row]}, {'repository':'https://example.invalid','commit':'abc'}, {'examples/train/grpo':{'zh':'GRPO 强化学习','en':'GRPO training'}})
    assert len(tasks)==2
    assert tasks[1]['url']=='https://example.invalid/tree/abc/examples/train/grpo'
    assert tasks[1]['cases'][0]['sources']==sources


def test_unrecognized_feature_group_cannot_silently_disappear():
    with pytest.raises(ValueError,match='Unknown feature group'):
        vr.make_tasks({'upstream_features':[{'group':'future_group'}]}, {}, {})


def test_vllm_template_contains_only_tests_and_concrete_example_tasks():
    tasks,results=inputs()
    assert tasks[0]['id']=='unit-tests'
    from feature_inventory import FLAT_TASKS
    assert all(t['id'].startswith('examples/') and
               ('/blob/' if t['id'] in FLAT_TASKS else '/tree/') in t['url']
               for t in tasks[1:])
    for english in (False,True):
        matrix=vr.support(tasks,results,english)
        assert 'NVIDIA / CUDA' in matrix and 'AMD / ROCm' in matrix
        assert 'swift/cli/' not in matrix
        ledger=sm.render_validation(json.loads((ROOT/'support/scope.json').read_text()),results,english)
        assert ledger.index('<a id="unit-tests">') < ledger.index('Host contracts:' if english else '主机契约：')


def test_example_names_are_owned_by_task_names_file():
    import feature_inventory as features
    names=json.loads((ROOT/'support/tasks.json').read_text())
    rows=features.example_tasks(json.loads((ROOT/'upstream/snapshot/source-tree.json').read_text()))
    assert all((row['description_zh'],row['description_en'])==(names[row['task_path']]['zh'],names[row['task_path']]['en']) for row in rows)
