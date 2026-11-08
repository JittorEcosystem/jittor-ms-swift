"""Generate the reader-facing matrix and validation ledger from existing records."""
import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from ascend_reuse import load_reuse, reuse_label, reuse_details
DEVICES=('cpu','cuda','rocm','ascend')
SUPPORT_DEVICES = ('cuda', 'rocm', 'ascend')
PASS={'supported','partial','bounded_pass'}
STATES=PASS|{'unverified','blocked','unsupported','not_applicable','failed'}
def anchor(value):return re.sub('[^a-z0-9]+','-',value.lower()).strip('-')
def inline(value):
    if value is None or value=='' or value==[]:return '—'
    if isinstance(value,dict):value='; '.join(str(k)+': '+inline(v) for k,v in value.items())
    elif isinstance(value,(list,tuple)):value=', '.join(inline(v) for v in value)
    return str(value).replace('|','/').replace('\n',' ').replace('<','&lt;')
def claim(case,device):
    value=case['backends'][device]
    if isinstance(value,str):
        value={'status':value,'run_id':case.get('runtime_evidence',{}).get(device),'test_nodes':case.get('test_nodes',[]),'selection':case.get('selection',{}).get(device)}
    if value['status'] not in STATES:raise ValueError('Unknown validation status')
    return value

def task_key(source):
    parts=source.split('/')
    if not source.startswith('examples/'):return source,'blob'
    depth=3 if parts[:2]==['examples','pytorch'] else 2
    return ('/'.join(parts[:depth]),'tree') if len(parts)>depth else (source,'blob')
def make_tasks(scope,lock,names):
    groups=defaultdict(list);tests=list(scope.get('cases',[]));cli_keys=set()
    for row in scope['upstream_features']:
        if row['group']=='tests':tests.append(row)
        elif row['group']=='examples':
            # CLI identities stay in scope and tutorial navigation, not task rows.
            cli_keys.add(row['sources'][0])
        elif row['group']=='example_tasks':
            key=row['task_path']
            kind = 'blob' if row.get('category') == 'official_example_script' else 'tree'
            groups[(key,kind)].append(row)
        else:raise ValueError('Unknown feature group: '+str(row['group']))
    names={key:value for key,value in names.items() if key not in cli_keys}
    if set(names)!={key for key,_ in groups}:raise ValueError('Task names must match discovered tasks')
    tasks=[dict(id='unit-tests',title={'zh':'单测','en':'Unit tests'},url=None,cases=tests)]
    groups_by_key = {key: (kind, cases) for (key, kind), cases in groups.items()}
    for key in names:
        kind, cases = groups_by_key[key]
        title=names[key]
        if set(title)!={'zh','en'} or any(not isinstance(x,str) or not x.strip() or len(x)>80 or re.search(r'[\n|\[\]<>]',x) for x in title.values()):raise ValueError('Invalid bilingual task name')
        tasks.append(dict(id=key,title=title,url=lock['repository']+'/'+kind+'/'+lock['commit']+'/'+key,cases=cases))
    ids=[anchor(t['id']) for t in tasks]
    if len(set(ids))!=len(ids) or not all(ids):raise ValueError('Task anchors collide')
    return tasks

def runs(results):return results.get('official_runs',results.get('runtime_runs',{}))
def recorded_configurations(results):
    reference=results.get('recorded_configurations')
    if not reference:return {}
    if reference.get('path')!='support/accepted-configurations.json':raise ValueError('Invalid configuration record path')
    payload=(Path(__file__).resolve().parents[1]/reference['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=reference.get('sha256'):raise ValueError('Configuration evidence digest mismatch')
    document=json.loads(payload)
    if document.get('schema_version')!=1:raise ValueError('Unknown configuration record schema')
    for record in document['tasks'].values():
        if record.get('result')!='passed' or record.get('device') not in DEVICES:raise ValueError('Invalid recorded configuration result')
        if record.get('provenance') not in ('historical_configuration','current_configuration'):raise ValueError('Missing original configuration provenance')
        if not record.get('evidence') or any(not re.fullmatch('[0-9a-f]{64}',e.get('sha256','')) for e in record['evidence']):raise ValueError('Missing retained configuration evidence')
        if not all(record.get(k) for k in ('scope_zh','scope_en','limitations_zh','limitations_en')):raise ValueError('Missing bilingual configuration scope')
    return document['tasks']

def recorded_label(record,english):
    if record.get('test_case_acceptance',{}).get('status')=='failed_adapted_tests':
        return ('最新适配回归失败；既有有限测试证据保留','Latest adapted regression failed; prior bounded test evidence retained')[int(english)]
    if record.get('test_case_acceptance',{}).get('status')=='passed_new_regression':
        return ('对应回归测试通过（新增用例）','Corresponding regression passed (new case)')[int(english)]
    if record.get('test_case_acceptance',{}).get('status')=='passed_adapted_tests':
        return ('对应测试通过（本地配置适配）','Corresponding tests passed (adapted local configuration)')[int(english)]
    if record.get('test_case_acceptance',{}).get('status')=='pending_evidence_audit':
        return ('功能/历史成果已有；新仓测试待核','Functional/historical evidence retained; new-repository tests pending audit')[int(english)]
    return ('历史配置通过','Historical configuration passed')[int(english)] if record['provenance']=='historical_configuration' else ('已测配置通过','Tested configuration passed')[int(english)]
def registered(cases,device):
    return [case for case in cases if claim(case,device)['status']!='unverified' or claim(case,device).get('selection') or claim(case,device).get('run_id') or case.get('limitations')]
def status(cases,device):
    states={claim(c,device)['status'] for c in cases}
    if states&PASS:return 'partial'
    # A failure or incompatibility in one selected configuration is not a task-wide conclusion.
    if states and len(states)==1 and next(iter(states)) in {'not_applicable','blocked'}:return next(iter(states))
    return 'unverified'
def label(state,english):
    labels={'partial':('部分验证','Partially verified'),'unverified':('未验证','Unverified'),'blocked':('阻塞','Blocked'),'unsupported':('未支持','Unsupported'),'not_applicable':('不适用','Not applicable'),'failed':('失败','Failed')}
    return labels[state][int(english)]
def validate(tasks,results):
    records=runs(results)
    retained=recorded_configurations(results)
    if retained:
        official=json.loads((Path(__file__).resolve().parents[1]/'support/tasks.json').read_text())
        if not set(retained)<=set(official):raise ValueError('Recorded configuration is not an official task')
    ids=[anchor(key) for key in records]
    if len(set(ids))!=len(ids):raise ValueError('Execution anchors collide')
    for task in tasks:
        for device in DEVICES:
            for case in registered(task['cases'],device):
                c=claim(case,device);run=records.get(c.get('run_id'))
                if c.get('run_id') and not run:raise ValueError('Missing execution record')
                if c['status'] in PASS and (not run or run.get('backend')!='jittor' or run.get('device')!=device or run.get('exit_code')!=0):raise ValueError('Accepted record is not matching candidate execution')
                if c['status']=='not_applicable' and not (case.get('limitations') or c.get('scope')):raise ValueError('Not applicable requires a reason')

def support(tasks,results,english):
    validate(tasks,results);suffix='.en' if english else ''
    retained=recorded_configurations(results)
    reuse=load_reuse()
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)', '', ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('Click a device status for tested configurations and results.' if english else '点击芯片状态查看已测配置与结果。'),'',
           '['+('Validation records' if english else '验证记录')+'](validation'+suffix+'.md) · ['+('Testing and acceptance rules' if english else '测试与验收规则')+'](testing'+suffix+'.md)','',
           '| '+('Task' if english else '任务')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |','|---|---|---|---|']
    for task in tasks:
        title=task['title']['en' if english else 'zh'];url=task['url'] or 'testing'+suffix+'.md'
        record=retained.get(task['id'])
        cells=[]
        for device in SUPPORT_DEVICES:
            text=recorded_label(record,english) if record and record['device']==device else label(status(task['cases'],device),english)
            if device=='ascend' and task['id'] in reuse:
                disposition=reuse_label(reuse[task['id']],english)
                text=disposition if text==label('unverified',english) else text+'; '+disposition
            cells.append('['+text+'](validation'+suffix+'.md#'+anchor(task['id'])+')')
        lines.append('| ['+title+']('+url+') | '+' | '.join(cells)+' |')
    return '\n'.join(lines).rstrip()+'\n'

def validation(tasks,results,english,preface=''):
    validate(tasks,results)
    retained=recorded_configurations(results)
    reuse=load_reuse()
    suffix='.en' if english else ''
    lines=['# '+('Validation records' if english else '验证记录'),'','[中文](validation.md) · [English](validation.en.md)', '', ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('Representative configurations and results by task and device.' if english else '按任务和芯片查看代表配置与验证结果。'),'',
           '['+('Support matrix' if english else '支持范围')+'](support'+suffix+'.md) · ['+('Testing' if english else '测试说明')+'](testing'+suffix+'.md)','']
    # Host tooling results belong in the execution summary, after task records.
    for task in tasks:
        lines+=['<a id="'+anchor(task['id'])+'"></a>','','## '+task['title']['en' if english else 'zh'],'']
        if task['url']:lines+=['['+('Official example' if english else '官方示例')+']('+task['url']+')','']
        lines+=['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|']
        for device in DEVICES:
            cases=registered(task['cases'],device)
            record=retained.get(task['id'])
            if device=='ascend' and task['id'] in reuse:
                row=reuse[task['id']]
                selected,boundary=reuse_details(row,english)
                evidence='['+('Reuse scope, source revisions and evidence index' if english else '复用范围、源码版本与证据索引')+'](../support/ascend-direct-reuse.json)'
                lines.append('| Ascend | '+inline(selected)+' | '+reuse_label(row,english)+' | '+evidence+' | '+inline(boundary)+' |')
                if not cases and not (record and record['device']==device):continue
            if record and record['device']==device:
                language='en' if english else 'zh'
                evidence='['+('Configuration and evidence hashes' if english else '配置与证据哈希')+'](../support/accepted-configurations.json)'
                lines.append('| '+{'cpu':'CPU','cuda':'NVIDIA / CUDA','rocm':'AMD / ROCm','ascend':'Ascend'}[device]+' | '+inline(record['scope_'+language])+' | '+recorded_label(record,english)+' | '+evidence+' | '+inline(record['limitations_'+language])+' |')
                if not cases:continue
            if device == 'cpu':
                cases = [case for case in cases if claim(case, device)['status'] != 'unverified'
                         or claim(case, device).get('selection') or claim(case, device).get('run_id')]
                if not cases:
                    continue
            if not cases:
                lines.append('| '+{'cpu':'CPU','cuda':'NVIDIA / CUDA','rocm':'AMD / ROCm','ascend':'Ascend'}[device]+' | '+('No configuration recorded' if english else '尚未登记配置')+' | '+label('unverified',english)+' | — | '+('Unverified' if english else '未验证')+' |');continue
            for case in cases:
                c=claim(case,device);run=runs(results).get(c.get('run_id'),{});state='partial' if c['status'] in PASS else c['status']
                if run and run.get('exit_code') not in (None,0):state='failed'
                selected={k:c[k] for k in ('selection','scope','test_nodes','hardware') if c.get(k)}
                selected.update({k:case[k] for k in ('models','parameters','oracle','tolerances') if case.get(k)})
                evidence='['+('Execution summary' if english else '执行摘要')+'](#execution-'+anchor(c['run_id'])+')' if c.get('run_id') else '—'
                lines.append('| '+{'cpu':'CPU','cuda':'NVIDIA / CUDA','rocm':'AMD / ROCm','ascend':'Ascend'}[device]+' | '+inline(case.get('id'))+'; '+(inline(selected) if selected else ('Selection not recorded' if english else '未记录选择细节'))+' | '+label(state,english)+' | '+evidence+' | '+inline(case.get('limitations') or ('Other configurations' if english else '其他配置'))+' |')
        lines.append('')
    lines+=['<a id="execution-results"></a>','','## '+('Execution summaries' if english else '执行摘要'),'']
    if results.get('passed') is not None:
        lines += [(f"Host contracts: {results['passed']} passed, {results.get('skipped',0)} skipped." if english else f"主机契约：{results['passed']} 通过，{results.get('skipped',0)} 跳过。"), '']
    records=runs(results)
    if not records:lines += [('No official candidate execution is registered.' if english else '尚未登记官方候选端执行。'),'']
    for key,run in records.items():
        lines+=['<a id="execution-'+anchor(key)+'"></a>','','### '+inline(key),'',
                '| '+('Field | Recorded value' if english else '字段 | 记录值')+' |','|---|---|']
        counts=Counter(r.get('outcome') for r in run.get('reports',[]) if r.get('when')=='call')
        summary={'backend':run.get('backend'),'device':run.get('device'),'hardware':run.get('hardware'),'exit_code':run.get('exit_code'),'collected_nodes':len(set(run.get('collected',[]))),'call_results':dict(counts),'versions':run.get('versions') or {k:v for k,v in run.items() if k.endswith('_version')},'upstream_commit':run.get('upstream_commit'),'framework_source_commit':run.get('framework_source_commit'),'fallback_before':run.get('fallback_before'),'fallback_after':run.get('fallback_after'),'placement_scope':run.get('placement_scope'),'command':run.get('command'),'error':run.get('error')}
        for field,value in summary.items():lines.append('| '+field+' | '+inline(value)+' |')
        lines+=['',('Original selected nodes:' if english else '原始选定节点：'),'']+['- `'+inline(node)+'`' for node in run.get('collected',[])]+['']
    return '\n'.join(lines).rstrip()+'\n'
