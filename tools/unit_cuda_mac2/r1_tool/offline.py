import os,sys,hashlib
from pathlib import Path
def offline(event,args):
    if event=='socket.connect' and isinstance(args[1],tuple):
        raise RuntimeError('network disabled')
sys.addaudithook(offline)
model=Path(os.environ['MODEL'])
name='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'
node='tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill'
src=Path(os.environ['SRC'])
case=src/node.split('::')[0]
assert hashlib.sha256(case.read_bytes()).hexdigest()=='097fbe19ce177121a67e5d83f2ccae2ad73e118a5465b93ab758a058a5f7c78f'
def install():
 import swift.model.model_meta as meta
 def snapshot(model_id_or_path,*args,revision=None,**kw):
    assert model_id_or_path==name and revision in (None,'master'),model_id_or_path
    return str(model)
 meta.safe_snapshot_download=snapshot
