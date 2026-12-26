"""Prepare an opt-in Jittor-only Qwen2 deployment profile in a fresh scratch directory."""
import hashlib
import os
from pathlib import Path
import shutil
import sys

def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Unexpected source revision: {path}')
    return raw.decode()

def insert(path, digest, anchor, addition):
    text = checked(path, digest)
    assert text.count(anchor) == 1
    text = text.replace(anchor, addition + anchor)
    compile(text, str(path), 'exec')
    path.write_text(text)

def prepare(source, target, cache):
    if os.environ.get('JITTOR_TORCH_SHIM') != '1':
        raise RuntimeError('Jittor-only profile')
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    insert(target / 'engine/arg_utils.py',
           '950cb3b650c081d6d36d43d73e3ecd669b44eabd4fe8395b92e399c7a89b8011',
           '        return ModelConfig(\n            model=self.model,',
           '''        from pathlib import Path as _Path
        import os as _os
        if _os.environ.get("JITTOR_TORCH_SHIM") != "1":
            raise RuntimeError("Jittor profile requires the shim")
        if not _Path(self.model).samefile(_os.environ["ASTRA3_MODEL"]):
            raise RuntimeError("Unexpected model")
        self.enforce_eager = True
''')
    insert(target / 'v1/worker/gpu_worker.py',
           'b0f39124f31ead3d2d20f1c6ac8696393c0ed6fed585ba8d31a4f7673e390407',
           "        # Wait for the previous step's sends so this forward pass cannot",
           '''        import jittor as _jt
        if _jt.runtime.backend_fallback != "error" or _jt.core.backend_fallback_count():
            raise RuntimeError("Unexpected Jittor fallback")
        if not getattr(self, "_astra3_observed", False):
            import json as _json
            import os as _os
            from pathlib import Path as _Path
            params = list(self.get_model().parameters())
            assert params and all(isinstance(p, _jt.Var) for p in params)
            assert self.vllm_config.model_config.enforce_eager
            devices = sorted(set(str(p.device) for p in params))
            assert devices == ["cuda:0"], devices
            record = dict(pid=_os.getpid(), devices=devices, eager=True,
                          parameters=sum(int(p.numel()) for p in params),
                          all_jittor=True, fallback_count=int(_jt.core.backend_fallback_count()))
            (_Path(_os.environ["B_EVIDENCE"]) / ("worker-%s.json" % _os.getpid())).write_text(_json.dumps(record))
            self._astra3_observed = True
''')
    caching = target / 'compilation/caching.py'
    checked(caching, '71d212452dde742fbf28b8a01ed29d3c08a7457ff7f8da2a20ce9d17e902c2cf')
    caching.write_text(checked(cache, '3b43f9fdf688078c05f4b63281d8450d167740db7319fe46bb1d363787c54a29'))

if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
