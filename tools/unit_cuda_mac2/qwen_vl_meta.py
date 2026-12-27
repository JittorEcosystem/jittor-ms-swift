from pathlib import Path
import hashlib
p=Path('candidate/py/lmdeploy/vl/model/qwen.py')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='fc671685d4d2e3ad96cf04b307b12cf856c85e2fbf317c56dbc4ece01b709f97'
src=p.read_text()
assert src.count('with init_empty_weights():')==1
p.write_text(src.replace('with init_empty_weights():','from transformers.modeling_utils import no_init_weights\n        with init_empty_weights(), no_init_weights():'))
