"""Compare only matching request prefixes. Physical slots can change across requests."""
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
rows=list(map(json.loads,(d/'prefix.jsonl').read_text().splitlines()))
data={}
for row in rows:
    stage=data.setdefault(row['phase'],{}).setdefault(row['index'],{})
    assert row['tag'] not in stage
    stage[row['tag']]=row
assert set(data)=={1,3}
def sampled(frames):
    return [v for v in frames.values() if 'logits' in v]
extra=[dict(phase=k,index=i,frame=r) for k,group in data.items() for i,r in group.items() if 'logits' not in r]
(d/'unscored.json').write_text(json.dumps(extra,indent=2))
print('unscored',[(e['phase'],e['index']) for e in extra])
data={k:sampled(v) for k,v in data.items()}
summary=[]
for i in range(min(len(data[1]),len(data[3]))):
    a,b=[data[k][i] for k in [1,3]]
    assert list(a)==list(b) and 'logits' in a
    x,y=a['inputs'],b['inputs']
    if x['ids']!=y['ids'] or x['positions']!=y['positions']:break
    tags=[t for t in a if t!='inputs' and a[t]['sha']!=b[t]['sha']]
    summary.append(dict(index=i,positions_equal=x['positions']==y['positions'],slots_equal=x['slots']==y['slots'],
                        different=tags,first=next(iter(tags),None),top_ids=[z['logits']['top'] for z in [a,b]],
                        values=[z['logits']['values'] for z in [a,b]]))
    if a['logits']['top'][0]!=b['logits']['top'][0]:break
assert summary
(d/'common-prefix.json').write_text(json.dumps(summary,indent=2))
print('comparable',len(summary),'first different',next(((r['index'],r['first']) for r in summary if r['first']),None))
