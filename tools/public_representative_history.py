"""Read the historical workflow index without changing release-level status."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from task_sources import TASK_SOURCES


ROOT = Path(__file__).resolve().parents[1]
INDEX = 'representative-history.json'
DEVICES = ('cpu', 'ascend')


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate history field {key}')
        result[key] = value
    return result


def load_history(registry, titles, lock, root=ROOT):
    """Check the file digest, source identities and every reported total."""
    ref = registry['representative_history']
    payload = (root / 'support' / INDEX).read_bytes()
    if ref['index'] != INDEX or hashlib.sha256(payload).hexdigest() != ref['sha256']:
        raise ValueError('Historical index differs from the reviewed public summary')
    data = json.loads(payload, object_pairs_hook=_unique_fields)
    expected = {'schema_version', 'revision', 'upstream', 'unit_nodes', 'ascend_not_passed', 'workflows'}
    if (set(data) != expected or data['schema_version'] != 1 or data['upstream'] != lock['commit']
            or data['revision'] != ref['revision']):
        raise ValueError('Historical index must be reviewed for this upstream snapshot')

    snapshot = root / 'upstream' / 'snapshot'
    paths = set(json.loads((snapshot / 'source-tree.json').read_bytes()))
    counts = Counter()
    for node, devices in data['unit_nodes'].items():
        path, separator, item = node.partition('::')
        if (not separator or not item or not path.startswith('tests/') or path not in paths
                or not (snapshot / path).is_file() or devices not in (['cpu'], ['ascend'], list(DEVICES))):
            raise ValueError(f'Invalid historical unit entry {node}')
        counts.update(devices)
        counts['overlap'] += len(devices) == 2
    if dict(counts) != ref['unit_nodes'] or data['ascend_not_passed'] != ref['ascend_not_passed']:
        raise ValueError('Historical unit totals do not match the public summary')

    # A directory prefix does not determine ownership. Use the reviewed script map.
    owners = {script: task for task, scripts in TASK_SOURCES.items() for script in scripts}
    if len(owners) != sum(map(len, TASK_SOURCES.values())):
        raise ValueError('A script has multiple owners')
    grouped = defaultdict(list)
    seen = set()
    pairs = Counter()
    for row in data['workflows']:
        if set(row) != {'device', 'script', 'model', 'zh', 'en'}:
            raise ValueError('Unexpected historical workflow fields')
        device, script = row['device'], row['script']
        task = owners.get(script)
        if task not in titles or script not in paths or device not in DEVICES or (script, device) in seen:
            raise ValueError(f'Invalid or repeated historical pair {script} on {device}')
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _./-]+', row['model'])
                or any(not row[k].strip() or re.search(r'[\r\n|<>]', row[k]) for k in ('zh', 'en'))):
            raise ValueError(f'Invalid public description for {script}')
        pairs[device] += 1
        seen.add((script, device))
        grouped[task].append(row)
    if dict(pairs) != ref['workflow_pairs']:
        raise ValueError('Historical workflow totals do not match the public summary')
    return dict(grouped)


def history_overview(registry, english):
    ref = registry['representative_history']
    counts = ref['unit_nodes']
    pairs = ref['workflow_pairs']
    unique = counts['cpu'] + counts['ascend'] - counts['overlap']
    total = sum(pairs.values())
    index = f'../support/{INDEX}'
    title = 'Historical CPU and Ascend coverage' if english else 'CPU 与昇腾历史覆盖'
    rows = ['<a id="representative-history"></a>', '', '### ' + title, '']
    if english:
        rows += [
            f'The [reviewed index]({index}) lists representative runs from revision {ref["revision"]}. '
            'They used earlier framework builds and include reduced inputs, functional checks and staged runs. '
            'The current release totals are unchanged. Raw execution receipts remain private.', '',
            '| Scope | CPU | Ascend | Counting rule |', '|---|---:|---:|---|',
            f'| Accepted official test nodes | {counts["cpu"]} | {counts["ascend"]} | '
            f'{counts["overlap"]} in common, {unique} distinct node IDs |',
            f'| Paired example workflows | {pairs["cpu"]} | {pairs["ascend"]} | '
            f'{total} backend pairs, counted separately from unit tests |', '',
            f'Another {ref["ascend_not_passed"]} Ascend checks did not pass. Native-only attempts are excluded. '
            'The task sections below identify the selected scripts and limits. A workflow result alone does not '
            'establish full-directory coverage, numerical agreement, training quality or performance.', '',
        ]
    else:
        rows += [
            f'[逐项索引]({index})列出第 {ref["revision"]} 版台账中使用早期框架版本的代表性验证。'
            '部分用例缩减了输入规模，部分仅检查功能或按阶段验收。当前发布的验收计数保持不变。原始运行回执未公开。', '',
            '| 范围 | CPU | 昇腾 | 计数口径 |', '|---|---:|---:|---|',
            f'| 已验收的官方单测节点 | {counts["cpu"]} | {counts["ascend"]} | '
            f'两侧重叠 {counts["overlap"]} 项，去重后 {unique} 项 |',
            f'| 原生与 Jittor 配对场景 | {pairs["cpu"]} | {pairs["ascend"]} | '
            f'共 {total} 对，单独统计，不计入单测 |', '',
            f'昇腾另有 {ref["ascend_not_passed"]} 项未通过。仅执行原生侧的尝试不计入配对。'
            '下方各任务列出实际脚本与验证边界。单个流程通过不能证明整目录覆盖、数值一致、训练质量或性能。', '',
        ]
    return rows


def workflow_lines(rows, lock, english, anchor):
    if not rows:
        return []
    title = 'Historical workflow pairs' if english else '历史配对场景'
    overview = 'Scope and counts' if english else '范围与计数'
    header = 'Device | Selected script | Model or configuration | Observed scope' if english else '设备 | 选定脚本 | 模型或配置 | 实测范围'
    lines = [f'<a id="history-{anchor}"></a>', '', f'### {title}', '',
             f'[{overview}](#representative-history)', '', f'| {header} |', '|---|---|---|---|']
    for row in rows:
        name = 'CPU' if row['device'] == 'cpu' else ('Ascend' if english else '昇腾')
        source = row['script']
        url = f'{lock["repository"]}/blob/{lock["commit"]}/{source}'
        detail = row['en' if english else 'zh']
        lines.append(f'| {name} | [`{source}`]({url}) | `{row["model"]}` | {detail} |')
    return lines + ['']
