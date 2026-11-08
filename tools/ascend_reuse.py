"""Present explicit historical reuse decisions without granting runtime support."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_reuse():
    plan = json.loads((ROOT / 'support/ascend-direct-reuse.json').read_text())
    review = json.loads((ROOT / 'support/legacy-ascend-review.json').read_text())
    official = json.loads((ROOT / 'support/tasks.json').read_text())
    records = {r['id']: r for r in review['records']}
    sources = {s['id']: s for s in plan['sources']}
    if plan['current_repository_acceptance'] is not False:
        raise ValueError('Historical reuse cannot grant current acceptance')
    if any(not re.fullmatch('[0-9a-f]{64}', s['sha256']) for s in sources.values()):
        raise ValueError('Missing reuse evidence hash')
    rows = {}
    for decision in plan['decisions'] + plan['artifact_reuse']:
        if decision['current_repository_acceptance'] is not False:
            raise ValueError('Historical reuse cannot grant current acceptance')
        if not decision.get('remaining_boundary_en'):
            raise ValueError('Missing English reuse boundary')
        if not set(decision.get('source_ids', [])) <= sources.keys():
            raise ValueError('Unknown reuse evidence source')
        for path in decision['task_paths']:
            if path not in official or not path.startswith('examples/'):
                raise ValueError('Unknown reuse task')
            matched = [records[rid] for rid in decision.get('record_ids', [])
                       if path in records[rid]['task_paths']]
            if decision['action'] == 'direct_reuse' and not matched:
                raise ValueError('Missing explicit reuse task ownership')
            row = rows.setdefault(path, {'decisions': [], 'records': []})
            row['decisions'].append(decision)
            for record in matched:
                if record not in row['records']:
                    row['records'].append(record)
    return rows


def reuse_label(row, english):
    export_only = all(d['action'] == 'reuse_export_flow' for d in row['decisions'])
    if export_only:
        return ('直接复用导出流程；加载待核', 'Reuse export flow; loading pending')[int(english)]
    return ('直接复用；新仓测试待核', 'Direct reuse; new-repository tests pending')[int(english)]


def reuse_details(row, english):
    if row['records']:
        if english:
            scope = '; '.join(r['id'] + ' (' + r['model'] + ')' for r in row['records'])
        else:
            scope = '；'.join(r['completed'] for r in row['records'])
        scope += ('; source: ' if english else '；源码：') + '; '.join(r['source_revision'] for r in row['records'])
    else:
        scope = row['decisions'][0]['existing_scope_en' if english else 'existing_scope']
    boundary = '; '.join(d['remaining_boundary_en' if english else 'remaining_boundary']
                         for d in row['decisions'])
    return scope, boundary
