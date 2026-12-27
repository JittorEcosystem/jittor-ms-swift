"""Read-only trace for the two first turns of the Llama 3.2 1B template comparison."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from jittor_vllm.worker import RuntimeEvidenceExtension

def install(model,folder,context):
    assert type(model).__name__=='LlamaForCausalLM' and len(model.model.layers)==16
    counts={1:0,3:0}
    state={}
    original=model.forward
    def log(**data):
        with (folder/'prefix.jsonl').open('a') as f:
            f.write(json.dumps(dict(phase=state['phase'],index=state['index'],**data))+'\n')
    def record(key,x):
        a=np.ascontiguousarray(x.float32().numpy())
        row=dict(tag=key,sha=hashlib.sha256(a.tobytes()).hexdigest(),shape=a.shape)
        if key=='logits':
            values=a.reshape(-1,a.shape[-1])[-1]
            ids=np.argsort(-values,kind='stable')[:6]
            row.update(top=ids.tolist(),values=values[ids].tolist())
        log(**row)
    def forward(input_ids,positions,*args,**kwargs):
        if not state.get('recorded'):
            import traceback
            import jittor as jt
            assert jt.flags.auto_graph_replay==0
            (folder/'worker-replay.json').write_text(json.dumps(dict(flag=int(jt.flags.auto_graph_replay),stack=traceback.format_stack()),indent=2))
            state['recorded']=True
        phase=int((folder/'phase').read_text())
        state['active']=phase in counts and counts[phase]<8
        if state['active']:
            state.update(phase=phase,index=counts[phase])
            counts[phase]+=1
            slots=context().slot_mapping
            if isinstance(slots,list):slots=slots[0]
            assert slots and input_ids is not None
            mapping={k:v.numpy().tolist() for k,v in slots.items() if v is not None}
            log(tag='inputs',ids=input_ids.numpy().tolist(),positions=positions.numpy().tolist(),slots=mapping)
        y=original(input_ids,positions,*args,**kwargs)
        if state['active']:record('final_norm',y)
        return y
    def wrap(m,name,tag):
        fn=getattr(m,name)
        def observed(*a,**kw):
            y=fn(*a,**kw)
            if state.get('active'):
                if isinstance(y,tuple):
                    for i,x in enumerate(y):
                        if x is not None:record(tag+'.'+str(i),x)
                else:record(tag,y)
            return y
        setattr(m,name,observed)
    model.forward=forward
    for i,layer in enumerate(model.model.layers):
        wrap(layer.self_attn,'forward',f'attention{i:02d}')
        wrap(layer,'forward',f'layer{i:02d}')
    wrap(model,'compute_logits','logits')
    return 16

class TraceExtension(RuntimeEvidenceExtension):
    def astra_llama_layers(self):
        from vllm.forward_context import get_forward_context
        return install(self.get_model(),Path(os.environ['OUT']),get_forward_context)
