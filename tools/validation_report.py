"""Generate the reader-facing matrix and validation ledger from existing records."""
import json
import re
from collections import defaultdict, Counter
DEVICES=('cpu','cuda','rocm','ascend')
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
    groups=defaultdict(list);tests=list(scope.get('cases',[]));example_names={}
    for row in scope['upstream_features']:
        if row['group']=='tests':tests.append(row)
        elif row['group']=='examples':groups[task_key(row['sources'][0])].append(row)
        elif row['group']=='example_tasks':
            key=row['task_path']
            groups[(key,'tree')].append(row)
            example_names[key]={'zh':row['description_zh'],'en':row['description_en']}
        else:raise ValueError('Unknown feature group: '+str(row['group']))
    names={**names,**example_names}
    if set(names)!={key for key,_ in groups}:raise ValueError('Task names must match discovered tasks')
    tasks=[dict(id='unit-tests',title={'zh':'单测','en':'Unit tests'},url=None,cases=tests)]
    for (key,kind),cases in sorted(groups.items()):
        title=names[key]
        if set(title)!={'zh','en'} or any(not isinstance(x,str) or not x.strip() or len(x)>80 or re.search(r'[\n|\[\]<>]',x) for x in title.values()):raise ValueError('Invalid bilingual task name')
        tasks.append(dict(id=key,title=title,url=lock['repository']+'/'+kind+'/'+lock['commit']+'/'+key,cases=cases))
    ids=[anchor(t['id']) for t in tasks]
    if len(set(ids))!=len(ids) or not all(ids):raise ValueError('Task anchors collide')
    return tasks

def runs(results):return results.get('official_runs',results.get('runtime_runs',{}))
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
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',
           ('Each task is verified using a representative configuration. Unverified configurations are pending; partial verification covers the configurations listed in the validation record.' if english else '每项任务按代表配置验收。未验证配置待验收；部分验证的配置范围见验证记录。'),'',
           '['+('Validation records' if english else '验证记录')+'](validation'+suffix+'.md) · ['+('Testing and acceptance rules' if english else '测试与验收规则')+'](testing'+suffix+'.md)','',
           '| '+('Task' if english else '任务')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    example_count=sum(task['id'].startswith('examples/') for task in tasks)
    if example_count:
        lines[8:8]=[(f'Includes {example_count} official example tasks, grouped by directory. Choose representative scripts and configurations within each task.' if english else
                     f'包含 {example_count} 个按目录归组的官方示例任务，每项可选择代表脚本和配置验收。'), '']
    for task in tasks:
        title=task['title']['en' if english else 'zh'];url=task['url'] or 'testing'+suffix+'.md'
        cells=['['+label(status(task['cases'],device),english)+'](validation'+suffix+'.md#'+anchor(task['id'])+')' for device in DEVICES]
        lines.append('| ['+title+']('+url+') | '+' | '.join(cells)+' |')
    return '\n'.join(lines).rstrip()+'\n'

def validation(tasks,results,english,preface=''):
    validate(tasks,results)
    suffix='.en' if english else ''
    lines=['# '+('Validation records' if english else '验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',
           ('Generated from the same scope and evidence as the support matrix. Each task has a stable section.' if english else '与支持表由同一份范围和证据生成，每项任务有固定章节。'),'',
           '['+('Support matrix' if english else '支持范围')+'](support'+suffix+'.md) · ['+('Testing' if english else '测试说明')+'](testing'+suffix+'.md)','']
    if preface:lines += [preface,'']
    for task in tasks:
        lines+=['<a id="'+anchor(task['id'])+'"></a>','','## '+task['title']['en' if english else 'zh'],'']
        if task['url']:lines+=['['+('Official task' if english else '官方任务')+']('+task['url']+')','']
        lines+=['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|']
        for device in DEVICES:
            cases=registered(task['cases'],device)
            if not cases:
                lines.append('| '+device.upper()+' | '+('No configuration recorded' if english else '尚未登记配置')+' | '+label('unverified',english)+' | — | '+('All configurations unverified' if english else '全部配置未验证')+' |');continue
            for case in cases:
                c=claim(case,device);run=runs(results).get(c.get('run_id'),{});state='partial' if c['status'] in PASS else c['status']
                if run and run.get('exit_code') not in (None,0):state='failed'
                selected={k:c[k] for k in ('selection','scope','test_nodes','hardware') if c.get(k)}
                selected.update({k:case[k] for k in ('models','parameters','oracle','tolerances') if case.get(k)})
                evidence='['+('Execution summary' if english else '执行摘要')+'](#execution-'+anchor(c['run_id'])+')' if c.get('run_id') else '—'
                lines.append('| '+device.upper()+' | '+inline(case.get('id'))+'; '+(inline(selected) if selected else ('Selection not recorded' if english else '未记录选择细节'))+' | '+label(state,english)+' | '+evidence+' | '+inline(case.get('limitations') or ('Other configurations' if english else '其他配置'))+' |')
        lines.append('')
    lines+=['<a id="execution-results"></a>','','## '+('Execution summaries' if english else '执行摘要'),'']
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
