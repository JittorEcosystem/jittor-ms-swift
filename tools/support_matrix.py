"""Validate evidence-backed device claims and generate the sole bilingual matrix."""
import argparse
import copy
import json
import math
import re
from pathlib import Path
from upstream_inventory import ROOT
BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')

def valid_tolerance(value):
    # bool is an int subclass; accept actual numeric values only.
    return ((type(value) is int and value >= 0) or
            (type(value) is float and math.isfinite(value) and value >= 0))

def lifecycle(run, nodes):
    if run.get('exit_code') != 0 or run.get('collection_errors') or not nodes or not set(nodes) <= set(run.get('collected', [])):
        raise ValueError('Missing or failed official test execution')
    for node in nodes:
        reports = [r for r in run.get('reports', []) if r.get('nodeid') == node]
        if {r.get('when') for r in reports} != {'setup', 'call', 'teardown'}:
            raise ValueError('Missing full setup/call/teardown lifecycle')
        if any(r.get('outcome') != 'passed' or r.get('wasxfail') for r in reports):
            raise ValueError('Skipped, xfailed or failed node cannot grant support')

def _validate_ascend_counts(run, placement):
    """Check the self-contained observation receipt without opening raw paths.

    Native Torch observations expose native_storage; candidate Var observations
    expose their actual location. Host/meta boundaries may coexist with NPU
    work, but they cannot supply the positive NPU observation count.
    """
    def count(value, allow_zero=False):
        return type(value) is int and value >= (0 if allow_zero else 1)

    def reject(detail):
        raise ValueError('Ascend per-node worker or observation counts contradict the receipt: ' + detail)

    backend = run.get('backend')
    if backend not in ('jittor', 'torch'):
        reject('missing independent runtime backend')
    threads = placement.get('threads')
    if (not count(placement.get('pid')) or type(threads) is not list
            or len(threads) != 1 or not count(threads[0])):
        reject('single-process evidence requires one positive thread ID and PID')
    for field in ('child_pids', 'spawn_events'):
        if type(placement.get(field)) is not list or placement[field]:
            reject(field)
    if not count(placement.get('thread_spawn_events'), allow_zero=True) or placement['thread_spawn_events'] != 0:
        reject('thread_spawn_events')
    worlds = placement.get('configured_world_sizes')
    world_names = {'WORLD_SIZE', 'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'SLURM_NTASKS'}
    if (type(worlds) is not dict or set(worlds) - world_names
            or any(type(value) is not str or value != '1' for value in worlds.values())):
        reject('configured_world_sizes')

    total = placement.get('tensor_observations')
    qualifying = placement.get('qualifying_tensor_observations')
    events = placement.get('trace_events')
    if (not count(total) or not count(qualifying) or not count(events)
            or qualifying != placement['tensors_observed'] or qualifying > total
            or events < total + 5):
        # The trace must contain every tensor observation, three lifecycle
        # reports, node_start and node_finish. It may retain additional events.
        reject('tensor/qualifying/trace event totals')
    observed = placement.get('observed_devices')
    if (type(observed) is not dict or not observed
            or any(type(name) is not str or not re.fullmatch(r'(?:cpu|npu)(?::\d+)?|meta', name)
                   or not count(value) for name, value in observed.items())
            or sum(observed.values()) != total):
        reject('observed_devices')
    npu_count = sum(value for name, value in observed.items() if name.split(':', 1)[0] == 'npu')
    if npu_count < qualifying:
        reject('host/meta tensors cannot supply the NPU count')

    physical = placement.get('physical_locations')
    allowed_locations = {'cpu', 'device', 'none', 'disk'} if backend == 'jittor' else {'native_storage'}
    if (type(physical) is not dict or not physical
            or set(physical) - allowed_locations
            or any(not count(value) for value in physical.values())
            or sum(physical.values()) != total):
        reject('physical_locations')
    required_location = 'device' if backend == 'jittor' else 'native_storage'
    if physical.get(required_location, 0) < qualifying:
        reject('physical residency cannot supply the qualifying count')

def validate_placement(run, nodes, device):
    for node in nodes:
        placement=run.get('node_placement',{}).get(node,{})
        if (placement.get('device') != device or type(placement.get('tensors_observed')) is not int
                or placement['tensors_observed'] <= 0 or placement.get('worker_scope') != 'single_process'
                or not re.fullmatch('[0-9a-f]{64}', placement.get('trace_sha256',''))):
            raise ValueError('Missing per-node tensor placement trace; parent probe cannot grant hardware support')
        if device == 'ascend':
            phases = placement.get('lifecycle', [])
            sources = placement.get('source_sha256', {})
            if (placement.get('placement_eligible') is not True
                    or placement.get('device_pass_eligible') is not True
                    or placement.get('lifecycle_complete') is not True
                    or placement.get('host_only_or_no_qualifying_tensor') is not False
                    or placement.get('observation_errors')
                    or placement.get('unexpected_accelerator_devices')
                    or placement.get('qualifying_tensor_observations') != placement['tensors_observed']
                    or len(phases) != 3 or {p.get('when') for p in phases} != {'setup', 'call', 'teardown'}
                    or any(p.get('outcome') != 'passed' or p.get('wasxfail') for p in phases)
                    or not sources or any(not re.fullmatch('[0-9a-f]{64}', digest) for digest in sources.values())):
                raise ValueError('Ascend per-node placement is incomplete, contradicted or not device-eligible')
            _validate_ascend_counts(run, placement)


def validate_official_test_bindings(run, nodes):
    """Bind the observed test file itself to the unchanged official snapshot."""
    from upstream_inventory import check
    expected = check()['files_sha256']
    for node in nodes:
        name = node.split('::', 1)[0].replace('\\', '/')
        digest = expected.get(name)
        bindings = run.get('node_placement', {}).get(node, {}).get('source_sha256', {})
        observed = {value for path, value in bindings.items() if isinstance(path, str)
                    and path.replace('\\', '/').endswith('/' + name)}
        if not digest or observed != {digest}:
            raise ValueError('Ascend node test source differs from the locked official file: ' + name)

def validate_claim(case, device, results, compatibility):
    run_id = case.get('runtime_evidence', {}).get(device)
    runs = results.get('runtime_runs', {})
    run = runs.get(run_id, {})
    nodes = case.get('test_nodes', [])
    if run.get('kind') != 'official-tests' or run.get('backend') != 'jittor' or run.get('device') != device:
        raise ValueError('Host evidence cannot promote a device without matching runtime evidence')
    if device == 'ascend' and run.get('launcher_exit_code') != 0:
        raise ValueError('Ascend requires a successful parent launcher receipt')
    if device == 'ascend':
        from unit_recipe import candidate_recipe
        compatibility, profile = candidate_recipe(compatibility, device)
        if run.get('framework_source_profile') != profile or run.get('framework_source_profile_after') != profile:
            raise ValueError('Ascend candidate source does not match its local unit profile')
    probe_kind = {'cpu':'cpu', 'cuda':'cuda', 'rocm':'cuda', 'ascend':'npu'}[device]
    if run.get('probe_device', '').split(':')[0] != probe_kind or not run.get('hardware'):
        raise ValueError('Missing hardware or mismatched probe')
    if run.get('platform_family') != device:
        raise ValueError('Hardware platform family differs from claim')
    if run.get('fallback_before') is None or run.get('fallback_after') != run.get('fallback_before'):
        raise ValueError('Fallback evidence missing or nonzero')
    if device == 'ascend' and (type(run.get('fallback_before')) is not int
            or type(run.get('fallback_after')) is not int or run['fallback_before'] < 0):
        raise ValueError('Ascend fallback counters require actual nonnegative integer observations')
    if run.get('upstream_commit') != compatibility['upstream_commit'] or run.get('library_version') not in compatibility['upstream_versions']:
        raise ValueError('Upstream identity mismatch')
    if run.get('framework_source_commit') != compatibility['framework_source_commit'] or run.get('runtime_source_sha256') != results['runtime_source_sha256']:
        raise ValueError('Framework or integration source identity mismatch')
    if run.get('compat_version') != compatibility['compat_version'] or run.get('jittor_version') != compatibility['framework_version'] or run.get('compat_source_commit') != compatibility['framework_source_commit'] or run.get('integration_version') != compatibility['version']:
        raise ValueError('Missing installed package versions')
    from upstream_inventory import expected_payload
    expected = expected_payload()
    if run.get('upstream_source_sha256') != expected or run.get('upstream_source_after_sha256') != expected:
        raise ValueError('Actual upstream source payload does not match pinned identity')
    if run.get('recipe_versions') != compatibility['recipe_versions']:
        raise ValueError('Companion recipe versions mismatch')
    lifecycle(run, nodes)
    validate_placement(run,nodes,device)
    if device == 'ascend':
        validate_official_test_bindings(run, nodes)
    oracle = runs.get(run.get('oracle_run_id'), {})
    if device == 'ascend' and oracle.get('launcher_exit_code') != 0:
        raise ValueError('Ascend oracle requires a successful parent launcher receipt')
    if oracle.get('backend') != 'torch' or oracle.get('kind') != 'official-tests' or oracle.get('device') != device or oracle.get('platform_family') != device:
        raise ValueError('Missing independent same-platform PyTorch oracle')
    if oracle.get('hardware') != run['hardware'] or oracle.get('upstream_commit') != run['upstream_commit'] or oracle.get('library_version') != run['library_version']:
        raise ValueError('Oracle hardware/upstream mismatch')
    if oracle.get('probe_device','').split(':')[0] != probe_kind or not oracle.get('torch_version') or not oracle.get('torch_file'):
        raise ValueError('Oracle identity/probe missing')
    if oracle.get('upstream_source_sha256') != expected or oracle.get('upstream_source_after_sha256') != expected or oracle.get('recipe_versions') != compatibility['recipe_versions']:
        raise ValueError('Oracle actual source/recipe differs')
    lifecycle(oracle, nodes)
    validate_placement(oracle,nodes,device)
    if device == 'ascend':
        validate_official_test_bindings(oracle, nodes)
    comparison = run.get('comparison', {})
    if comparison.get('kind') != 'official_assertions' or not set(nodes) <= set(comparison.get('reviewed_nodes', [])):
        raise ValueError('Numerical assertion review does not cover claimed nodes')
    if not comparison.get('description') or not valid_tolerance(comparison.get('atol')) or not valid_tolerance(comparison.get('rtol')):
        raise ValueError('Missing numerical comparison scope/tolerances')

def validate(scope, results, compatibility):
    for case in scope['cases'] + scope.get('upstream_features', []):
        if set(case['backends']) != set(BACKENDS):
            raise ValueError('All four hardware families required')
        for device, status in case['backends'].items():
            if status not in ('unverified','supported','partial','unsupported','not_applicable'):
                raise ValueError('Unknown support status')
            if status in ('supported','partial'):
                validate_claim(case, device, results, compatibility)
            if status in ('unsupported','not_applicable','partial') and not case.get('limitations'):
                raise ValueError('Qualified support status requires a documented limitation')

def refresh_features(scope, catalog, paths):
    """Discover missing official rows without promoting or erasing existing evidence."""
    from feature_inventory import discover
    discovered = discover(catalog, paths)
    existing = scope.get('upstream_features', [])
    old = {item['id']: item for item in existing}
    if len(old) != len(existing):
        raise ValueError('Duplicate upstream feature ids')
    wanted = {item['id'] for item in discovered}
    if set(old) - wanted:
        raise ValueError('Upstream features disappeared; explicitly review stale rows before updating')
    result = copy.deepcopy(scope)
    rows = []
    for feature in discovered:
        row = copy.deepcopy(old.get(feature['id'], {
            'backends': {backend: 'unverified' for backend in BACKENDS},
            'test_nodes': [], 'runtime_evidence': {},
        }))
        if any(status in ('supported', 'partial') for status in row['backends'].values()):
            if any(row.get(key) != feature.get(key) for key in ('sources', 'discovery_ids', 'symbols')):
                raise ValueError('Accepted feature provenance changed; explicit review required: ' + feature['id'])
        row.update(feature)
        rows.append(row)
    result['upstream_features'] = rows
    return result

def feature_sections(scope, results, english):
    from feature_inventory import GROUP_TITLES
    rows = scope.get('upstream_features', [])
    if not rows:
        return []
    language = 'en' if english else 'zh'
    commit = results['upstream_commit'] if 'upstream_commit' in results else json.loads((ROOT/'compatibility.json').read_text())['upstream_commit']
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    base = lock['repository'] + '/blob/' + commit + '/'
    labels = {'unverified':'待验收','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    tests=[row for row in rows if row['group']=='tests']
    cells=[]
    for device in BACKENDS:
        statuses=[row['backends'][device] for row in tests]
        if any(value in ('supported','partial') for value in statuses):value='Partial' if english else '部分'
        elif statuses and all(value=='unsupported' for value in statuses):value='Unsupported' if english else '不支持'
        elif statuses and all(value=='not_applicable' for value in statuses):value='Not applicable' if english else '不适用'
        else:value='Unverified' if english else '未验证'
        cells.append(value)
    suffix='.en' if english else ''
    lines=['## '+('Tests and examples' if english else '单测与示例'),'',
           ('Each public CLI command is one task; independent commands are not merged into a single cli directory. Only official candidate evidence contributes to the test summary. Passing selected nodes does not accept every behavior in a module.' if english else '每个公开 CLI 命令是一项任务，不将独立命令合并成整个 cli 目录。单测汇总仅依据官方候选端证据。选定节点通过不代表模块中全部行为均验收。'),'',
           '| '+('Item' if english else '项目')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|',
           '| ['+('Unit tests' if english else '单测')+'](testing'+suffix+'.md) | '+' | '.join(cells)+' |']
    for group in ('examples',):
        for row in (item for item in rows if item['group'] == group):
            source=row['sources'][0]
            command=('swift megatron ' if '/_megatron/' in source else 'swift ')+source.rsplit('/',1)[-1].removesuffix('.py').replace('_','-')
            title=command
            sources = row['sources']
            title = '['+title+']('+base+sources[0]+')'
            if len(sources)>1:
                title += ' '+(' / '.join('['+str(i+2)+']('+base+path+')' for i,path in enumerate(sources[1:])))
            if row.get('limitations'):
                title += '<br>'+('Limit: ' if english else '限制：')+row['limitations'].replace('|','/').replace('\n',' ')
            cells = []
            for device in BACKENDS:
                status = row['backends'][device]
                value = status if english else labels[status]
                if status in ('supported','partial'):
                    value += ' ('+results['runtime_runs'][row['runtime_evidence'][device]]['hardware']+')'
                cells.append(value.replace('|','/'))
            lines.append('| '+title+' | '+' | '.join(cells)+' |')
        lines.append('')
    return lines

def render_details(scope, results, english):
    from acceptance_text import current_tests, acceptance
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)', '', ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'']
    lines += current_tests(results,english)
    lines += [(('Recorded host contracts: %s passed, %s skipped; no numerical/device acceptance.' if english else '已记录主机契约：%s 通过、%s 跳过；不代表数值或设备验收。') % (results['passed'],results['skipped'])),'']
    if results.get('host_selection'):
        lines += [('Measured host selection: ' if english else 'Host 测试选择：')+', '.join('`'+path+'`' for path in results['host_selection']),'']
    lines += acceptance(english,tensor_container=False)
    lines += [('**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. The selected configuration defines the acceptance scope. Other configurations remain unverified; partial verification records the covered configurations.' if english else '**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。以选定配置为验收范围。其他配置保持未验证；部分验证记录已覆盖的配置。'),'']
    lines += [('The table combines one unit-test summary with executable official scripts/CLI entries. Required assets and dependencies follow the pinned source. A module row does not assert every parameterized node passed.' if english else '表格将单测汇总为一行，与可执行的官方脚本/CLI 入口并列。所需资源与依赖以固定来源为准；模块行不表示所有参数化节点均通过。'),'']
    lines += feature_sections(scope,results,english)
    return '\n'.join(lines)

def report_inputs(scope):
    from validation_report import make_tasks
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    names=json.loads((ROOT/'support/tasks.json').read_text())
    return make_tasks(scope,lock,names)

def render(scope, results, english):
    from validation_report import support
    return support(report_inputs(scope),results,english)

def render_validation(scope, results, english):
    from validation_report import validation
    return validation(report_inputs(scope),results,english)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update',action='store_true');a=p.parse_args()
    scope=json.loads((ROOT/'support/scope.json').read_text());results=json.loads((ROOT/'support/results.json').read_text());compatibility=json.loads((ROOT/'compatibility.json').read_text())
    from upstream_inventory import check, catalog as derive_catalog, SNAPSHOT
    check()
    catalog = derive_catalog()
    paths = json.loads((SNAPSHOT/'source-tree.json').read_text())
    refreshed = refresh_features(scope, catalog, paths)
    if not a.update and refreshed != scope:
        raise ValueError('Official capability rows are missing or stale; run --update and review')
    scope = refreshed
    validate(scope,results,compatibility)
    if a.update:
        (ROOT/'support/scope.json').write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n', encoding='utf-8', newline='\n')
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md');text=render(scope,results,english)
        if a.update:path.write_text(text, encoding='utf-8', newline='\n')
        elif path.read_text()!=text:raise ValueError('Stale support matrix; run --update')
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md');text=render_validation(scope,results,english)
        if a.update:path.write_text(text, encoding='utf-8', newline='\n')
        elif not path.exists() or path.read_text()!=text:raise ValueError('Stale validation ledger; run --update')
    print('Validated support evidence and bilingual matrix')
if __name__=='__main__':main()
