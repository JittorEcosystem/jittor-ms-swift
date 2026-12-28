import numpy as np
from transformers import AutoProcessor
import frame_input as f
p=AutoProcessor.from_pretrained('Qwen/Qwen2-VL-7B-Instruct',local_files_only=True).video_processor
for t,h,w in [(4,112,112),(5,112,140),(6,84,112),(4,224,224),(4,129,143),(4,336,336)]:
    v=np.random.default_rng(42).integers(256,size=(t,h,w,3),dtype=np.uint8)
    def run(fn):
        p._preprocess=fn.__get__(p)
        o=p(videos=[v],return_tensors='pt',do_sample_frames=False)
        return {k:x.numpy().copy() for k,x in o.items()}
    x=run(f.original)
    y=run(f.grouped)
    assert x.keys()==y.keys() and all(np.array_equal(x[k],y[k]) and x[k].dtype==y[k].dtype for k in x)
    print('PASS',t,h,w,x['video_grid_thw'])
