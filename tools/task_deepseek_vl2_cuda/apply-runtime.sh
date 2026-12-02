#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 2
SITE=$1
JITTOR_SOURCE=$2

python3 - "$SITE/timm/__init__.py" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
guard = """import torch as _torch

if not hasattr(_torch.jit, '_overload_method'):
    _torch.jit._overload_method = lambda method: method

"""
if not source.startswith(guard):
    compile(guard + source, str(path), "exec")
    path.write_text(guard + source)
PY

python3 - "$JITTOR_SOURCE/jittor/compat/torch/installers/data.py" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = """    def __iter__(self):
        if int(self.num_workers or 0) > 0:
            self._iterator = _MultiProcessingDataLoaderIter(self)
        else:
            self._iterator = _SingleProcessDataLoaderIter(self)
        return self._iterator"""
new = """    def __iter__(self):
        # The compatibility loader uses threads rather than isolated workers.
        # Keep host collation on the training thread to avoid shared graph state.
        self._iterator = _SingleProcessDataLoaderIter(self)
        return self._iterator"""
if new not in source:
    assert source.count(old) == 1
    source = source.replace(old, new)
anchor = """    def __next__(self):
        batch_indices = next(self._batch_iter)
        batch = _tensor_dataset_batch(self._loader, batch_indices)"""
replacement = """    def __next__(self):
        batch_indices = next(self._batch_iter)
        with jt.flag_scope(use_cuda=0):
            return self._collate_on_host(batch_indices)

    def _collate_on_host(self, batch_indices):
        batch = _tensor_dataset_batch(self._loader, batch_indices)"""
if replacement not in source:
    assert source.count(anchor) == 1
    source = source.replace(anchor, replacement)
compile(source, str(path), "exec")
path.write_text(source)
PY

python3 - "$JITTOR_SOURCE/jittor/backends/cuda/kernels/nn/softmax_cuda.py" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
before = """        def grad(self, grad_x):
            x = self.save_vars
"""
after = before + """            if grad_x.dtype != x.dtype:
                grad_x = grad_x.cast(x.dtype)
"""
if after not in source:
    assert source.count(before) == 2
    source = source.replace(before, after)
    compile(source, str(path), "exec")
    path.write_text(source)
PY
