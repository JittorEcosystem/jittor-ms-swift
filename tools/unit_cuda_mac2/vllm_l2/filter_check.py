from pathlib import Path
import ast
import numpy as np
from types import SimpleNamespace as NS
for d in ('oc29b','on29v2'):
    fn=next(f for f in ast.parse(Path(d,'scores.py').read_bytes()).body if isinstance(f,ast.FunctionDef) and f.name=='capture')
    mask=next(x for x in fn.body if isinstance(x,ast.If) and ('discard_request_mask' in ast.unparse(x.test) or 'emitted' in ast.unparse(x.test)))
    for partial in (True,False):
        ns=dict(self=NS(discard_request_mask=NS(np=np.array([partial]))),emitted=int(not partial))
        assert eval(compile(ast.Expression(mask.test),'mask','eval'),ns)==partial
    print('PASS',d,'prefill / emitted')
