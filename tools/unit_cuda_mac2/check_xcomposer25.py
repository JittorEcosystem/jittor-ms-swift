"""Check the original FP16 call and the loader return without loading any weights."""

import ast
import inspect
from pathlib import Path
import subprocess
import tempfile


def definition(path, owner, name):
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == owner)
    return next(node for node in cls.body if getattr(node, 'name', None) == name)


def signature(root):
    init = definition(root / 'infer_engine/transformers_engine.py', 'TransformersEngine', '__init__')
    init.body = [ast.Pass()]
    scope = {}
    exec('from __future__ import annotations\n' + ast.unparse(init), scope)
    return inspect.signature(scope['__init__'])


def main():
    here = Path(__file__).resolve().parent
    upstream = here.parents[1] / 'upstream/snapshot'
    source = upstream / 'source/swift'
    test = upstream / 'tests/test_align/test_template/test_vision.py'
    fn = next(x for x in ast.parse(test.read_text()).body if getattr(x, 'name', '') == 'test_xcomposer2_5')
    call = fn.body[0].value
    assert len(call.args) == 2 and not call.keywords and isinstance(fn.body[-1], ast.Assert)
    assert ast.unparse(call.args[1]) == 'torch.float16'
    args = [None, ast.literal_eval(call.args[0]), ast.unparse(call.args[1])]
    old = signature(source)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for name in ['infer_engine/transformers_engine.py', 'model/models/internlm.py']:
            (copy / name).parent.mkdir(parents=True)
            (copy / name).write_bytes((source / name).read_bytes())
        subprocess.run(['git', 'apply', '-p5', str(here / 'xcomposer25.patch')], cwd=copy, check=True)
        new = signature(copy)
        assert new.bind(*args).arguments == new.bind(*args[:2], torch_dtype=args[-1]).arguments
        assert old.parameters.keys() == new.parameters.keys()
        for name, param in old.parameters.items():
            if name == 'torch_dtype':
                param = param.replace(kind=param.POSITIONAL_OR_KEYWORD)
            assert param == new.parameters[name]
        for sig, pos, kw in [(old, args, {}), (new, args + [0], {}), (new, args, {'torch_dtype': args[-1]})]:
            try:
                sig.bind(*pos, **kw)
            except TypeError:
                continue
            raise AssertionError('unexpected argument binding')
        loader = definition(copy / 'model/models/internlm.py', 'Xcomposer2Loader', 'get_model')
        assert ast.unparse(loader.body[-1]) == 'return model'
        assert len([n for n in ast.walk(loader) if isinstance(n, ast.Call)
                    and getattr(n.func, 'id', '') == 'patch_output_to_input_device']) == 2
    print('PASS XComposer2.5 call binding, loader return and device hook sites')


if __name__ == '__main__':
    main()
