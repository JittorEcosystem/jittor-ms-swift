"""Render reviewed, public-only summaries of original Swift unit-test runs.

Raw logs and their machine identifiers remain outside the repository.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
CORE = '507742d6c03fcad9a8609d078811dc5c4f7eea00'
FAILURE_ZH = {
    'c-find-sub-module-no-build-failure': '首次 Jittor 运行在原节点收集前因精确核心未缓存而触发 BuildNotAllowed；后续 CPU 复测另行保留。',
    'sdar-candidate-l2': '原始 student 梯度断言失败：student_lp.grad 为 None；后续修正运行另行保留。',
    'ray-gkd-oracle-scheduler-cpu4': '一个原始调度节点未能从记录的 Swift protocol 导入 Message。',
    'ray-gkd-oracle-cpu5': '一个原始无 padding 拼接断言失败，其余四节点通过。',
    'ray-gkd-candidate-cuda4': '运行器在收集官方节点前退出；此回执不证明官方测试通过。',
    'transformers-engine-candidate': '解析 Qwen 模型时收集失败，未执行原始节点。',
    'transformers-engine-candidate-v2': '解析 Qwen 模型时收集失败，未执行原始节点。',
    'transformers-engine-candidate-v3': '解析 Qwen 模型时收集失败，未执行原始节点。',
    'pretrain-minimal-candidate-v1-official': '兼容层缺少真实 SummaryWriter，实现前原始训练节点失败。',
    'pretrain-minimal-native-v2-junit': '原始原生节点因 Value.__init__ 缺少 dtype 参数失败。',
    'pretrain-minimal-native-junit': '原始原生节点在 ModelScope 模型解析时失败。',
}


def load_records():
    data = json.loads((ROOT / 'support/public-unit-executions.json').read_text())
    if data.get('schema_version') != 1 or len(data.get('batches', [])) != 100:
        raise ValueError('Unexpected official execution inventory')
    if len({row['id'] for row in data['batches']}) != 100:
        raise ValueError('Duplicate public execution anchor')
    allowed = {'id', 'backend', 'device', 'hardware', 'nodes', 'node_outcomes',
               'selected_count', 'passed', 'failed', 'skipped', 'exit_code',
               'collection_errors', 'fallback_before', 'fallback_after',
               'upstream_commit', 'swift_version', 'torch_version',
               'jittor_version', 'compat_version', 'core_commit', 'command', 'launcher',
               'command_status', 'public_reproduction_command',
               'wrapper_unpublished', 'console_retained_privately', 'level_note',
               'failure_summary', 'public_summary_anchor'}
    for row in data['batches']:
        if set(row) != allowed or row['upstream_commit'] not in (None, UPSTREAM):
            raise ValueError('Unreviewed execution field or upstream revision')
        if (not re.fullmatch(r'[a-z0-9-]+', row['id']) or row['backend'] not in ('jittor', 'torch') or
                row['public_summary_anchor'] != 'execution-' + row['id']):
            raise ValueError('Invalid execution identity')
        if (row['selected_count'] != len(set(row['nodes'])) or
                len(row['node_outcomes']) != row['selected_count'] or
                [value['nodeid'] for value in row['node_outcomes']] != row['nodes'] or
                any(set(value) != {'nodeid', 'setup', 'call', 'teardown'} for value in row['node_outcomes'])):
            raise ValueError('Node evidence differs from selected IDs')
    return data


def batch_anchor(row):
    return 'execution-' + row['id']


def batch_links(records, files, device, english):
    paths = files.split('; ')
    matches = [row for row in records if row['device'] == device and any(
        any(node.startswith(path + '::') for node in row['nodes']) or
        (row['command'] and path in row['command']) for path in paths)]
    return ', '.join('[{} {} · {}/{}/{}{}](#{})'.format(
        'Jittor' if row['backend'] == 'jittor' else 'PyTorch',
        row['id'], row['passed'], row['failed'], row['skipped'],
        (' · '+('collection error' if english else '收集错误')) if row['collection_errors'] else '',
        batch_anchor(row)) for row in matches) or (
        'Pending' if english else '待补')


def execution_lines(english):
    data = load_records()
    lines = ['<a id="execution-results"></a>', '',
             '## ' + ('Execution results' if english else '执行结果'), '',
             ('These are reviewed public-field extracts from original official pytest receipts. Each batch is separate: retries and native references are not added to selected-node coverage. Full private logs, machine paths and internal receipt hashes are not published. `$CANDIDATE_PY` and `$ORACLE_PY` denote the actual candidate/reference interpreters; `$EVIDENCE` denotes the original output root; `$LOCAL_WRAPPER` denotes an unpublished task-local wrapper. Commands below retain the actual CLI arguments after replacing path roots and omitting shell stdout redirection. Run from the pinned Swift checkout with the matching isolated environment. The public [runner](../tools/run_upstream_tests.py) and [testing notes](testing.en.md) describe the repository entry.' if english else
              '以下为原始官方 pytest 回执的已核对白名单公开摘录。重跑批次和独立参考不累加到选定节点覆盖数。私有原始日志、机器路径及内部回执哈希不公开。`$CANDIDATE_PY`、`$ORACLE_PY` 分别表示实跑候选/参考解释器，`$EVIDENCE` 表示原输出根，`$LOCAL_WRAPPER` 表示未发布的任务局部包装器。下方命令替换路径根并省略 shell 标准输出重定向，原 CLI 参数不变；需在固定 Swift 源码及对应隔离环境中执行。仓内[运行器](../tools/run_upstream_tests.py)和[测试说明](testing.md)说明公开入口。'), '',
             ('[Public redacted batch index](../support/public-unit-executions.json)' if english else '[公开脱敏批次索引](../support/public-unit-executions.json)'), '']
    for row in data['batches']:
        backend = 'Jittor' if row['backend'] == 'jittor' else 'Independent PyTorch' if english else '独立 PyTorch'
        if row['backend'] == 'jittor':
            backend = 'Jittor'
        lines += ['<a id="' + batch_anchor(row) + '"></a>', '',
                  '### ' + backend + ' · ' + row['id'], '',
                  '| ' + ('Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback' if english else '设备 | 选定 | 通过 | 失败 | 跳过 | 收集错误 | 退出码 | fallback') + ' |',
                  '|---|---:|---:|---:|---:|---:|---:|---|']
        fb = (str(row['fallback_before']) + ' → ' + str(row['fallback_after'])
              if row['fallback_before'] is not None and row['fallback_after'] is not None else
              ('Not instrumented' if english else '未检测'))
        lines += ['| ' + row['device'].upper() + ((' · ' + row['hardware']) if row['hardware'] else '') +
                  ' | ' + ' | '.join(str(row[k]) if row[k] is not None else ('Unverified' if english else '未核实') for k in ('selected_count', 'passed', 'failed', 'skipped', 'collection_errors', 'exit_code')) + ' | ' + fb + ' |', '']
        if row['fallback_before'] is not None:
            lines += [('Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.' if english else 'fallback 数值为原父进程探针；工作器内张量驻留须另核原始 trace，不能仅由此字段推断。'), '']
        version = ('Swift ' + str(row['swift_version']) if row['swift_version'] else ('Swift version not recorded' if english else 'Swift 版本未记录'))
        version += '; ' + ('Jittor/compat ' + str(row['jittor_version']) + ' / ' + str(row['compat_version']) + ', torch API ' + str(row['torch_version'])
                             if row['backend'] == 'jittor' else 'native PyTorch ' + (str(row['torch_version']) if row['torch_version'] else ('version not recorded' if english else '版本未记录')))
        lines += [('Software: ' if english else '实测软件：') + version + '; [Swift source](https://github.com/modelscope/ms-swift/commit/' + UPSTREAM + ')' +
                  (('; [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/' + CORE + ')') if row['core_commit'] == CORE else '') + '.', '']
        if row['id'] == 'gptq-jittor-original':
            lines += ['[Reviewed Jittor source repair](https://github.com/King-Wood-Shen/jittor/commit/700275e2933608dc3da6fbd6bbee648c4baf5a1d).', '']
        if row['id'] == 'gptq-jittor-original':
            lines += [('Exact public Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 revision d7fdadddc1f49d915647a33696a10023602b528e; 252 quantized layers, 74 parameters and 1117 buffers were traced on CUDA. All four official replies matched the independent native original and five framework-fallback checks stayed zero. Optional AutoGPTQ compiled CUDA kernels were unavailable; numerical logits L2 and synchronized L4 remain pending.' if english else '精确公开模型 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 修订 d7fdadddc1f49d915647a33696a10023602b528e；252 个量化层、74 个参数和 1117 个 buffer 实际驻留 CUDA。原例四条回复与独立原生原例一致，五次框架 fallback 检查均为零。AutoGPTQ 可选编译 CUDA 核不可用；逐元素 logits L2 与同步 L4 尚待验收。'), '']
        if row['failure_summary']:
            lines += [('Failure boundary: ' if english else '失败边界：') + (row['failure_summary'] if english else FAILURE_ZH[row['id']]), '']
        if row['nodes']:
            lines += [('Complete collected official node IDs:' if english else '实际收集的完整官方 nodeid：'), '']
            lines += ['- [`' + node + '`](https://github.com/modelscope/ms-swift/blob/' + UPSTREAM + '/' + node.split('::', 1)[0] + ')' for node in row['nodes']]
            lines += ['']
        else:
            lines += [('No official node was collected; the failed collection remains visible.' if english else '未收集到官方节点；原收集失败保留。'), '']
        lines += [('Original CLI (path roots substituted; stdout redirection omitted):' if english else '实跑 CLI（路径根改用变量；省略标准输出重定向）：') if row['command'] else
                  ('Original command cannot be independently recovered from the retained runner.' if english else '现存运行器无法独立还原当时实跑命令。'), '']
        if row['command']:
            lines += ['```bash', row['command'], '```', '']
        lines += [('Original task launcher: ' if english else '原任务启动脚本：') + ('`' + row['launcher'] + '`' if row['launcher'] else ('Not recoverable' if english else '未能还原')) +
                  ('. Task-local launcher is not included in this public repository.' if english else '。任务局部启动脚本未纳入本公开仓库。'), '']
        command_state = row['command_status'] if english else (
            '已核实实跑 CLI 参数；私有解释器、输出与包装器路径根改用变量，省略 shell 输出重定向' if row['command'] and row['wrapper_unpublished'] else
            '已核实实跑 CLI 参数；私有解释器及输出路径根改用变量，省略 shell 输出重定向' if row['command'] else
            '现存运行器不能独立还原历史原命令及进程退出码；JUnit/控制台原件仍仓外保留' if row['id'].endswith('junit') else
            '现存运行器不能独立还原历史原命令；此处仅列仓内复现入口')
        lines += [('Command provenance: ' if english else '命令来源：') + command_state + '.', '']
        note = row['level_note']
        if isinstance(note, dict):
            note = note['en' if english else 'zh']
        if note:
            lines += [('Run boundary: ' if english else '阶段边界：') + note, '']
        if row['public_reproduction_command']:
            lines += [('Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):' if english else '仓内复现入口（不同于未发布的包装器；不复现其 resolver/observer 行为）：') if row['wrapper_unpublished'] else
                      ('Public reproduction entry; original command is not recoverable, so equivalence is unverified:' if english else '公开复现入口；原命令未能还原，等价性待核：'), '',
                      '```bash', row['public_reproduction_command'], '```', '']
        lines += [('Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.' if english else '等级边界：此处仅为原始官方 pytest 结果。数值对照和性能另列；整行单测尚未验收。'), '']
    lines += ['<a id="execution-performance-companions"></a>', '',
              '### ' + ('Companion performance measurements (not official pytest)' if english else '配套性能测量（非官方 pytest）'), '',
              ('The task-local benchmark scripts named below were run under separate candidate and native interpreters; they are not the repository official-test runner and are not published as a reproducible tool here.' if english else '下列任务局部 benchmark 脚本分别由候选与独立原生解释器执行；它们不是仓内官方测试运行器，本次也未作为可复现工具发布。'), '',
              '| ' + ('Source test file | Task-local tool | Measured case | Candidate/native latency ratio | Peak allocation ratio | Result / boundary' if english else '对应测试文件 | 任务局部工具 | 测量场景 | 候选/原生延迟比 | 峰值分配比 | 结果 / 边界') + ' |',
              '|---|---|---|---:|---:|---|']
    for perf in data['performance']:
        for case in perf['cases']:
            scope = perf['scope'] if english else {
                'teacher-advantage': '两个选定 CUDA 辅助场景；峰值等于实测存活基线',
                'multi-teacher': '三个选定 CUDA 辅助场景',
                'rlsd': '仅四个前向分支；反向性能尚未覆盖',
                'ray-gkd': '仅限定教师输出提取；完整任务未覆盖',
            }[perf['id']]
            lines.append('| `' + perf['original_test_file'] + '` | `' + perf['benchmark_tool'] + '` | ' + case['name'] + ' | ' + format(case['latency_ratio'], '.3f') + ' | ' + format(case['peak_ratio'], '.3f') + ' | ' +
                         (('Passed' if english else '通过') if perf['passed'] else ('Failed' if english else '失败')) + '; ' + scope + ' |')
    lines += ['', ('These measurements are companions to selected original nodes, not additional official pytest passes or a whole-row L4 claim.' if english else '这些测量与选定官方节点配套，不增加官方 pytest 通过数，也不表示整行 L4 通过。'), '']
    return lines
