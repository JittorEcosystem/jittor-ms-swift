#!/usr/bin/env bash
set -euo pipefail
umask 077

backend=${1:?Usage: run.sh native or jittor}
case "$backend" in native|jittor) ;; *) exit 2 ;; esac
tool=$(cd "$(dirname "$0")" && pwd -P)
: "${TTS_SWIFT_SOURCE:?Pinned Swift checkout required}"
: "${TTS_NATIVE_PYTHON:?Native CUDA Python required}"
: "${TTS_OUTPUT:?New result directory required}"
: "${CUDA_VISIBLE_DEVICES:?Two allocated CUDA devices required}"
[[ $TTS_SWIFT_SOURCE = /* && $TTS_NATIVE_PYTHON = /* && $TTS_OUTPUT = /* ]]
IFS=, read -r gpu0 gpu1 rest <<< "$CUDA_VISIBLE_DEVICES"
[[ -n $gpu0 && -n $gpu1 && -z $rest ]]
test "$(git -C "$TTS_SWIFT_SOURCE" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
git -C "$TTS_SWIFT_SOURCE" diff --quiet HEAD --
mkdir "$TTS_OUTPUT"
cd "$TTS_OUTPUT"
export TTS_SWIFT_SOURCE TTS_OUTPUT TTS_NATIVE_PYTHON
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MODELSCOPE_CACHE=${MODELSCOPE_CACHE:-"$TTS_OUTPUT/modelscope"}
export HF_HOME=${HF_HOME:-"$TTS_OUTPUT/hf"}
export PYTHONPATH="$TTS_SWIFT_SOURCE" JITTOR_TORCH_SHIM=0
export PATH="$TTS_OUTPUT/bin:$PATH"
mkdir bin
recipe="$TTS_SWIFT_SOURCE/examples/models/qwen3_tts"
"$TTS_NATIVE_PYTHON" - <<'PYTORCH_PREFLIGHT'
import torch
import transformers

assert not hasattr(torch, "_torch_compat_install_context")
assert transformers.__version__ == "4.57.3"
assert torch.cuda.device_count() == 2
assert all("RTX 4090" in torch.cuda.get_device_name(i) for i in range(2))
PYTORCH_PREFLIGHT

if [[ $backend == native ]]; then
    cat > bin/swift <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
exec "$TTS_NATIVE_PYTHON" -u "$TTS_SWIFT_SOURCE/swift/cli/main.py" "$@"
LAUNCH
    "$TTS_NATIVE_PYTHON" -u "$recipe/prepare_data.py"
    infer_python=$TTS_NATIVE_PYTHON
else
    : "${TTS_JITTOR_PYTHON:?Jittor CUDA Python required}"
    : "${TTS_CANDIDATE_SITE:?Unmodified fingerprinted Jittor site required}"
    : "${TTS_NATIVE_PARQUET:?Parquet produced by the native official prepare_data.py required}"
    : "${CUDA_HOME:?CUDA 13 toolkit required}"
    "$TTS_NATIVE_PYTHON" "$tool/stage_compat.py" "$TTS_CANDIDATE_SITE" "$TTS_OUTPUT/jittor-site"
    "$TTS_NATIVE_PYTHON" -u - <<'PY'
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from swift import load_dataset

assert len(load_dataset("qsdong/Qwen3-1.7-TTS-SFT-Furina")[0]) == 832
table = pq.read_table(os.environ["TTS_NATIVE_PARQUET"])
assert table.num_rows == 832
cache = Path(os.environ["MODELSCOPE_CACHE"]).resolve()
original = os.environ.get("TTS_ORIGINAL_MODELSCOPE_CACHE")

def relocate(value):
    old = Path(value)
    if old.is_file():
        return value
    relative = old.relative_to(original) if original else value.split("/modelscope/",1)[1]
    new = cache / relative
    assert new.is_file(), new
    return str(new)

for name in ("audios", "ref_audios"):
    index = table.schema.get_field_index(name)
    field = table.schema.field(index)
    rows = [[relocate(path) for path in row] for row in table.column(index).to_pylist()]
    table = table.set_column(index, field, pa.array(rows, type=field.type))
pq.write_table(table, "tts_data.parquet")
PY
    export TTS_JITTOR_PYTHON
    export TTS_JITTOR_PATH="$TTS_OUTPUT/shim:$TTS_OUTPUT/jittor-site:$TTS_SWIFT_SOURCE${TTS_JITTOR_DEPS:+:$TTS_JITTOR_DEPS}"
    export JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_CUDA_KERNEL_MATH=strict backend_fallback=error
    export CUDA_HOME JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" JT_USE_PARALLEL_OP_COMPILER=0
    export JT_BUILD_NCCL_INCLUDE_PATH="$CUDA_HOME/include" JT_BUILD_NCCL_LIB_PATH="$CUDA_HOME/lib"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$CUDA_HOME/lib" NVCC_PREPEND_FLAGS="-L$CUDA_HOME/lib"
    export LD_PRELOAD="$CUDA_HOME/lib/libnvrtc.so.13${LD_PRELOAD:+:$LD_PRELOAD}"
    export JITTOR_HOME="$TTS_OUTPUT/jittor-cache" JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1
    export JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_DISABLE=1
    export JT_USE_SFRL_ALLOCATOR=1 JITTOR_ADAMW_PARK_MOMENTS=1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
    export JITTOR_DIST_RENDEZVOUS_DIR="$TTS_OUTPUT/rdzv"
    unset JITTOR_TORCH_DISTRIBUTED_STORE_FILE
    mkdir "$JITTOR_HOME" "$JITTOR_DIST_RENDEZVOUS_DIR"
    JITTOR_TORCH_SHIM=1 PYTHONPATH="$TTS_OUTPUT/jittor-site" "$TTS_JITTOR_PYTHON"         -m jittor.compat.shim.deploy --target "$TTS_OUTPUT/shim"
    TTS_STORE_PORT=$("$TTS_NATIVE_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export TTS_STORE_PORT
    cat > bin/tts-rank <<'RANK'
#!/usr/bin/env bash
set -euo pipefail
export MASTER_ADDR=127.0.0.1 MASTER_PORT="$TTS_STORE_PORT"
export PYTHONPATH="$TTS_JITTOR_PATH" JITTOR_TORCH_SHIM=1
exec "$TTS_JITTOR_PYTHON" -u "$TTS_SWIFT_SOURCE/swift/cli/sft.py" "$@"
RANK
    cat > bin/swift <<'LAUNCH'
#!/usr/bin/env bash
set -euo pipefail
test "$1" = sft
shift
exec "$TTS_NATIVE_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 --no-python "$TTS_OUTPUT/bin/tts-rank" "$@"
LAUNCH
    chmod +x bin/tts-rank
    infer_python=$TTS_JITTOR_PYTHON
fi
chmod +x bin/swift
"$TTS_NATIVE_PYTHON" - "$recipe/train.sh" "$backend" <<'PY'
import os
from pathlib import Path
import shlex
import sys

recipe = Path(sys.argv[1]).read_text()
assert recipe.count("CUDA_VISIBLE_DEVICES=0,1") == 1
recipe = recipe.replace("CUDA_VISIBLE_DEVICES=0,1", "CUDA_VISIBLE_DEVICES="+shlex.quote(os.environ["CUDA_VISIBLE_DEVICES"]))
if sys.argv[2] == "jittor":
    assert recipe.count("--dataloader_num_workers 4") == 1
    recipe = recipe.replace("--dataloader_num_workers 4", "--dataloader_num_workers 0")
Path("train.sh").write_text(recipe)
PY
bash train.sh
"$TTS_NATIVE_PYTHON" - "$recipe/infer.py" <<'PY'
import json
from pathlib import Path
import sys
checkpoints=[p for p in Path("output").glob("v*/checkpoint-*") if (p/"trainer_state.json").is_file()]
assert checkpoints
checkpoint=max(checkpoints,key=lambda p:int(p.name.split("-")[-1]))
state=json.loads((checkpoint/"trainer_state.json").read_text())
assert state["global_step"]==state["max_steps"]==103, state["global_step"]
source=Path(sys.argv[1]).read_text()
placeholder="output/Qwen3-TTS-12Hz-1.7B-Base/vx-xxx/checkpoint-xxx"
assert source.count(placeholder)==1
Path("infer.py").write_text(source.replace(placeholder,str(checkpoint)))
PY
if [[ $backend == jittor ]]; then
    export PYTHONPATH="$TTS_JITTOR_PATH" JITTOR_TORCH_SHIM=1
fi
CUDA_VISIBLE_DEVICES="$gpu0" "$infer_python" -u infer.py
PYTHONPATH="" JITTOR_TORCH_SHIM=0 "$TTS_NATIVE_PYTHON" - <<'PY'
from hashlib import sha256
from pathlib import Path
import numpy as np
import soundfile as sf
path=Path("output.wav")
wave, sr=sf.read(path)
assert sr==24000 and len(wave)>=sr and np.isfinite(wave).all() and np.abs(wave).max()>1e-4
print("Qwen3-TTS WAV",len(wave),sr,sha256(path.read_bytes()).hexdigest())
PY
