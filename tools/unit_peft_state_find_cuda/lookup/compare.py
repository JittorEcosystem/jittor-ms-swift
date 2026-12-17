"""Validate unchanged original model lookup on real CUDA-resident modules.

This is a protocol/residency audit. It grants no numerical, training or timing credit.
"""
import argparse,hashlib,json
from pathlib import Path
NODE='tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module'
SOURCE='9e7f0ff6c50a05e8a9673563bda1f6c6cd5b0f8eee28a5619c8d26bc805066ba'
def load(root,backend):
 report=root/'test_find_sub_module-official.json';trace=root/'test_find_sub_module-placement.jsonl'
 d=json.loads(report.read_text());assert d['exit_code']==0 and d['backend']==backend and d['device']=='cuda' and d['collected']==[NODE]
 assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and not d['collection_errors']
 assert d['upstream_source_sha256']==d['upstream_source_after_sha256']
 assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
 assert not any(r.get('wasxfail') for r in d['reports'])
 if backend=='jittor':assert d['fallback_before']==d['fallback_after']==0 and '/compat/shim/' in d['torch_file']
 else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
 rows=[json.loads(x) for x in trace.read_text().splitlines() if x.strip()]
 def unique(kind):
  found=[r for r in rows if r['kind']==kind];assert len(found)==1;return found[0]
 fixture=unique('fixture');assert fixture['source_sha256']==SOURCE and fixture['original_node']==NODE
 model=unique('cuda_model');assert model['requested_model_id']=='damo/nlp_structbert_sentence-similarity_chinese-base'
 assert model['parameter_count']==201 and model['buffer_count']==2
 assert model['parameter_devices']==model['buffer_devices']==['cuda:0'] and model['parameter_dtypes']==['float32']
 lookup=unique('original_lookup');assert lookup['original_source_unchanged'] and lookup['query']=='query' and lookup['result_not_none']
 assert lookup['result_type']=='list' and lookup['returned_module_count']==len(lookup['returned_modules'])==12
 assert all(x=={'module_type':'Linear','parameter_devices':['cuda:0']} for x in lookup['returned_modules'])
 return dict(model=model,lookup=lookup,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [report,trace]})
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
 n=load(a.native,'torch');c=load(a.candidate,'jittor');assert n['model']==c['model'] and n['lookup']==c['lookup']
 out=dict(node_id=NODE,passed=True,scope='GPU model residency and original module lookup protocol',L2='N/A original has no numeric assertion',L3='N/A original has no training trajectory',L4='N/A original has no performance requirement',native=n,candidate=c,whole_C_goal_complete=False)
 a.output.write_text(json.dumps(out,indent=2)+'\n');print('CUDA protocol passed; no numerical credit')
if __name__=='__main__':main()
