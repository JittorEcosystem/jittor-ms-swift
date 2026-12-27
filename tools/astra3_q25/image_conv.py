"""Enable the Conv3d path only in a fresh, private Qwen2.5-VL image overlay."""
import ast
import hashlib
import json
import os
from pathlib import Path


def activate(root, model_id, node, out):
    if (model_id != 'Qwen/Qwen2.5-VL-3B-Instruct'
            or node != 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl'
            or os.environ.get('VLLM_PLUGINS') != 'jittor_vllm_runtime_guard'):
        raise ValueError('Incorrect image profile')
    root = Path(root).resolve(strict=True)
    if root.parent != Path('/tmp').resolve() or not root.name.startswith('astra3-qwen25-single-'):
        raise ValueError('Expected an isolated scratch directory')
    path = root / 'vllm-overlay/vllm/model_executor/models/qwen2_5_vl.py'
    if path.resolve() != path or path.stat().st_nlink != 1:
        raise ValueError('Expected a private model implementation')
    src = path.read_bytes()
    before = hashlib.sha256(src).hexdigest()
    if before != '5ab99e05b62613c061def4afa72a3262d5f4c451470614ffb77c4890d41c966d':
        raise ValueError(f'Unexpected overlay revision {before}')
    cls, = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)
            and n.name == 'Qwen2_5_VisionPatchEmbed']
    ctor, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__']
    proj, = [n for n in ctor.body if isinstance(n, ast.Assign)
             and ast.unparse(n.targets[0]) == 'self.proj']
    assert ast.unparse(proj.value.func) == 'Conv3dLayer'
    lines = src.splitlines(keepends=True)
    lines.insert(proj.end_lineno, b'        self.proj.enable_linear = False\n')
    patched = b''.join(lines)
    compile(patched, str(path), 'exec')
    path.write_bytes(patched)
    report = dict(node=node, before=before, after=hashlib.sha256(patched).hexdigest(),
                  enable_linear=False)
    (Path(out) / 'image-profile.json').write_text(json.dumps(report, indent=2))
