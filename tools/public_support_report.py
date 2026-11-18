"""Render the public bilingual support table from a strict presentation registry.

Raw run receipts and their machine identities are intentionally outside this source.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIOR_REVISION = 'c8517d65cdc47284eee86c89cbb06a353071625f'
DEVICES = ('cuda', 'rocm', 'ascend')
ALL_DEVICES = ('cpu',) + DEVICES
NAMES = {'cpu':'CPU','cuda':'NVIDIA / CUDA','rocm':'AMD / ROCm','ascend':'Ascend'}
LABELS = {
    'tested': ('已测配置','Tested config'),
    'historical': ('历史通过','Historical pass'),
    'pending': ('待复验','Recheck pending'),
    'failed': ('回归失败','Regression failed'),
    'unverified': ('未验证','Unverified'),
    'partial': ('部分验证','Partially verified'),
}

def anchor(value):
    return re.sub('[^a-z0-9]+','-',value.lower()).strip('-')

def inputs():
    registry=json.loads((ROOT/'support/public-task-summary.json').read_text())
    all_titles=json.loads((ROOT/'support/tasks.json').read_text())
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    from validation_report import make_tasks
    discovered=make_tasks(scope,lock,all_titles)
    titles={task['id']:task['title'] for task in discovered[1:]}
    if registry.get('schema_version')!=1 or set(registry['tasks'])!=set(titles):
        raise ValueError('Public task registry differs from official task order')
    if registry['unit_tests']['status']!='partial' or set(registry['unit_tests'])!={'status','categories'}:
        raise ValueError('Invalid official unit inventory')
    for task,row in registry['tasks'].items():
        if set(row)!={'devices'} or not set(row['devices'])<=set(DEVICES):raise ValueError('Invalid public device row')
        for record in row['devices'].values():
            if set(record)!={'status','config_count','configurations','source_version'}:raise ValueError('Non-whitelisted public field')
            if record['status'] not in LABELS or record['status']=='partial':raise ValueError('Invalid task status')
            count=record['config_count']
            if count is not None and (type(count) is not int or count<1 or record['status'] not in ('tested','historical')):
                raise ValueError('Unverified count')
            for config in record['configurations']:
                if not set(config)<= {'model','precision'} or not config.get('model'):
                    raise ValueError('Non-whitelisted configuration')
                if config['model'] not in {'InternLM2 reward','Qwen2.5-1.5B','Qwen2-0.5B','TinyLlama','synthetic tiny Llama'}:
                    raise ValueError('Unknown public model family')
                if config.get('precision') not in (None,'FP32','FP16','BF16','NF4'):
                    raise ValueError('Unknown public precision')
            if record['source_version'] not in ('pinned-swift','earlier-swift','prior-record'):
                raise ValueError('Unknown public source revision')
    return registry,titles,lock

def unit_totals(unit):
    cats=unit['categories']
    if len({x['id'] for x in cats})!=len(cats):raise ValueError('Duplicate unit category')
    total={'cpu_host':sum(x['cpu_host'] for x in cats)}
    for level in ('L1','L2','L3','L4'):
        total[level]=sum(x['cuda'][level] for x in cats)
    return total

def status(record,english):
    if not record:return LABELS['unverified'][int(english)]
    text=LABELS[record['status']][int(english)]
    count=record['config_count']
    if count:
        text+=(' · '+str(count)+(' config' if count==1 else ' configs') if english else ' · '+str(count)+' 配置')
    return text

def task_url(key,lock):
    kind='blob' if key.endswith(('.py','.sh')) else 'tree'
    return lock['repository']+'/'+kind+'/'+lock['commit']+'/'+key

def support(registry,titles,lock,english):
    suffix='.en' if english else ''
    total=unit_totals(registry['unit_tests'])
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',
           ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('Device cells show only a bounded status and deduplicated coverage. Click for configuration, evidence and exclusions.' if english else '设备格仅显示限定状态与去重覆盖数；点击查看配置、证据和未覆盖范围。'),'',
           '['+('Validation records' if english else '验证记录')+'](validation'+suffix+'.md) · ['+('Testing and acceptance rules' if english else '测试与验收规则')+'](testing'+suffix+'.md)','',
           '| '+('Task' if english else '任务')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |','|---|---|---|---|']
    unit='Partially verified · '+str(total['L1'])+' nodes' if english else '部分验证 · '+str(total['L1'])+' 节点'
    lines.append('| ['+('Unit tests' if english else '单测')+'](testing'+suffix+'.md) | ['+unit+'](validation'+suffix+'.md#unit-tests) | ['+status(None,english)+'](validation'+suffix+'.md#unit-tests) | ['+status(None,english)+'](validation'+suffix+'.md#unit-tests) |')
    for key,title in titles.items():
        cells=[]
        for dev in DEVICES:
            value=status(registry['tasks'][key]['devices'].get(dev),english)
            cells.append('['+value+'](validation'+suffix+'.md#'+anchor(key)+')')
        lines.append('| ['+title['en' if english else 'zh']+']('+task_url(key,lock)+') | '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'

def unit_lines(registry,english):
    unit=registry['unit_tests'];total=unit_totals(unit)
    lines=[('Only unchanged official upstream test cases are counted here. Parameterized cases count by collected node; L1–L4 overlap and must not be summed. L4 counts companion performance comparisons. Historical results do not certify current default pins.' if english else '此节只统计未改动的上游官方测试用例。参数化方法按实际收集节点计数；L1–L4 有交集，不得相加。L4 为配套性能对照；历史结果不证明当前默认固定版本通过。'),'',
        ('[Upstream test source index](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests) (source index, not execution evidence).' if english else '[上游测试源码索引](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests)（源码索引，非运行证据）。'),'',
           '| '+('Category | CPU/host cases | CUDA L1 | CUDA L2 | CUDA L3 | CUDA L4' if english else '类别 | CPU/主机用例 | CUDA L1 | CUDA L2 | CUDA L3 | CUDA L4')+' |','|---|---:|---:|---:|---:|---:|']
    for cat in unit['categories']:
        lines.append('| '+cat['en' if english else 'zh']+' | '+str(cat['cpu_host'])+' | '+' | '.join(str(cat['cuda'][l]) for l in ('L1','L2','L3','L4'))+' |')
    lines+=['| '+('Total' if english else '合计')+' | '+str(total['cpu_host'])+' | '+' | '.join(str(total[l]) for l in ('L1','L2','L3','L4'))+' |','',
            ('CUDA L1 and L2 are bounded selected cases; L3 has no accepted cases. The raw execution evidence is retained outside this public summary; publication is pending.' if english else 'CUDA L1 与 L2 均为选定用例的限定结果；L3 尚无验收用例。原始运行证据留存于公开摘要之外，公开证据待补。'),'']
    return lines

def validation(registry,titles,lock,english):
    suffix='.en' if english else ''
    lines=['# '+('Validation records' if english else '验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',
           ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           '['+('Support matrix' if english else '支持范围')+'](support'+suffix+'.md) · ['+('Testing' if english else '测试说明')+'](testing'+suffix+'.md)','',
           '<a id="unit-tests"></a>','', '## '+('Unit tests' if english else '单测'),'']
    lines+=unit_lines(registry,english)
    total=unit_totals(registry['unit_tests'])
    lines+=['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|',
            '| CPU | '+(str(total['cpu_host'])+' original host cases; CUDA levels not applicable' if english else str(total['cpu_host'])+' 个官方主机用例；CUDA 等级不适用')+' | '+LABELS['partial'][int(english)]+' | '+('Pending publication' if english else '待公开')+' | '+('Other host cases' if english else '其他主机用例')+' |',
            '| NVIDIA / CUDA | L1 '+str(total['L1'])+', L2 '+str(total['L2'])+', L3 '+str(total['L3'])+', L4 '+str(total['L4'])+' | '+LABELS['partial'][int(english)]+' | '+('Pending publication' if english else '待公开')+' | '+('Other official nodes and current default pins' if english else '其他官方节点及当前默认固定版本')+' |',
            '| AMD / ROCm | — | '+LABELS['unverified'][int(english)]+' | — | — |',
            '| Ascend | — | '+LABELS['unverified'][int(english)]+' | — | — |','']
    for key,title in titles.items():
        lines+=['<a id="'+anchor(key)+'"></a>','','## '+title['en' if english else 'zh'],'',
                '['+('Official example' if english else '官方示例')+']('+task_url(key,lock)+')','',
                '| '+('Device | Selected configuration / source | Result | Evidence | Not covered' if english else '设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|']
        for dev in ALL_DEVICES:
            record=registry['tasks'][key]['devices'].get(dev)
            if not record:
                lines.append('| '+NAMES[dev]+' | '+('No accepted selected configuration' if english else '尚无已验收选定配置')+' | '+status(None,english)+' | — | '+('No device-wide claim' if english else '不作设备整体通过声明')+' |')
                continue
            configs=record['configurations']
            selections=', '.join(c['model']+((' '+c['precision']) if c.get('precision') else '') for c in configs)
            if not selections:selections='Selected configuration in fixed prior record' if english else '固定旧版记录中的选定配置'
            version=record['source_version']
            if version=='pinned-swift':
                revision='['+('Swift source revision' if english else 'Swift 源码版本')+'](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)'
            elif version=='earlier-swift':
                revision='['+('Swift source revision' if english else 'Swift 源码版本')+'](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e)'
            else:
                revision=('Source revision in fixed prior record' if english else '源码版本见固定旧版记录')
            selected=selections+'; '+revision
            evidence='['+('Fixed prior public record' if english else '固定旧版公开记录')+'](https://github.com/JittorEcosystem/jittor-ms-swift/blob/'+PRIOR_REVISION+'/docs/validation.md#'+anchor(key)+')'
            boundary=('Prior bounded result only; current default pins, other models, precisions and topology remain unverified.' if english else '仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。')
            if record['status']=='failed':boundary=('Latest adapted regression failed; prior result and failure remain in the fixed record. No pass promoted.' if english else '最新适配回归失败；旧版保留既有结果及失败，不提升通过状态。')
            elif record['status']=='pending':boundary=('Historical reuse needs recheck against this repository.' if english else '历史复用需按本仓重新核验。')
            lines.append('| '+NAMES[dev]+' | '+selected+' | '+status(record,english)+' | '+evidence+' | '+boundary+' |')
        lines.append('')
    return '\n'.join(lines)+'\n'

def render(update=False):
    registry,titles,lock=inputs()
    for english in (False,True):
        suffix='.en' if english else ''
        for name,content in [('support',support(registry,titles,lock,english)),('validation',validation(registry,titles,lock,english))]:
            path=ROOT/'docs'/(name+suffix+'.md')
            if update:path.write_text(content)
            elif path.read_text()!=content:raise ValueError('Stale public '+name+' page: '+path.name)
    return 1+len(titles)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--update',action='store_true');args=p.parse_args()
    print('Validated',render(args.update),'public task rows')
