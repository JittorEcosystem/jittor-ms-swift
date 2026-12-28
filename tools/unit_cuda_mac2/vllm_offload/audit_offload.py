"""Verify one offload run locally. This does not grant numerical acceptance."""
import csv, hashlib, json, re, sys
from pathlib import Path
from xml.etree import ElementTree as ET

def verify(d):
    root=d.parent
    job,step=d.name.split('.')
    ident=json.loads((d/'identity.json').read_bytes())
    candidate=ident['candidate']
    side='candidate' if candidate else 'native'
    assert (root/f'{side}.job').read_text().strip()==job
    node=next(l[5:] for l in (root/'submit.sh').read_text().splitlines() if l.startswith('node='))
    assert f'PASS {node} {side}' in (root/f'{side}-check.log').read_text().splitlines()
    receipt=json.loads((d/'pytest-end.json').read_bytes())
    assert receipt==({'pytest_exit':0,'fallback':0} if candidate else {'pytest_exit':0})
    assert (d/'exit').read_text().strip()=='0'
    case,=ET.parse(d/'official-original.xml').iter('testcase')
    assert len(case)==0 and case.get('classname')=='tests.test_align.test_vllm_vlm'
    assert case.get('name')==node.split('::')[1]
    sid,card,host=(d/'step.txt').read_text().split()
    assert sid==d.name and card.isdigit()
    assert f'job_{job}/step_{step}/' in (d/'cgroup.txt').read_text()
    assert re.search(r'ConstrainDevices\s*= yes',(d/'slurm-config.txt').read_text())
    for key in (job,sid):
        row,=[l for l in (root/'acct.psv').read_text().splitlines() if l.startswith(key+'|')]
        assert f'|COMPLETED|0:0|{host}|' in row and 'gres/gpu=1' in row.split('|')[-1].split(',')
    gpu,=(d/'gpu.csv').read_text().splitlines()
    assert 'RTX 4090' in gpu and ident['uuid']==gpu.split(', ')[1]
    with (d/'gpu-monitor.csv').open() as f:
        series=list(csv.reader(f,skipinitialspace=True))[1:]
    assert series and all(x[1]==ident['uuid'] for x in series)
    peak=max(int(x[2].split()[0]) for x in series)
    log=(d/'raw.log').read_text(errors='replace')
    assert 'Total CPU offloaded parameters:' in log and '1 passed' in log
    records=list(d.glob('worker-*.json'))
    if candidate:
        assert records
        for path in records:
            worker=json.loads(path.read_bytes())
            assert worker['fallback_baseline']==0 and worker['runtime_checks']
            assert all(t['status']=='passed' for t in worker['runtime_checks'])
            assert any(t.get('device')=='cuda:0' for t in worker['runtime_checks'])
    source='d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f'
    checks=(d/'source-check').read_text().splitlines()
    for line in (root/f'{side}.sha256').read_text().splitlines():
        digest,name=line.split(None,1)
        assert name+': OK' in checks
        if name.endswith('/tests/test_align/test_vllm_vlm.py'):
            assert digest==source
        elif (root/name).is_file():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    engine=json.loads((d/'engine.json').read_bytes())
    assert engine['gpu_memory_utilization']==.6 and engine['enforce_eager']
    paths=[d/n for n in ('raw.log','official-original.xml','step-full.txt','gpu-monitor.csv','pytest-end.json','source-check')]+records
    return dict(node=node,side=side,step=sid,host=host,gpu_count=1,peak_mib=peak,engine=engine,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    for arg in sys.argv[1:]:
        print(json.dumps(verify(Path(arg))))
